import asyncio
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.cli.debate import DEFAULT_ROUNDS, parse_positive_number
from arena.config.logging import get_logger
from arena.debate.e7 import (
    HAND_CHECK_FILE,
    RESULTS_FILE,
    compute_results,
    load_finished_pairs,
    pick_motions,
    save_results,
)
from arena.debate.models import E7Condition, E7ResultModel
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.json_lines_file_helper import JsonLinesFileHelper
from arena.models.motion import DatasetMotionModel
from arena.rag.models import Document, Method, SearchFilters, SearchRequest
from arena.rag.sources import read_jsonl
from arena.web.services.research import ResearchService

logger = get_logger(__name__)

MOTION_FILE = Path("data/motions.jsonl")
DEFAULT_FOLDER = Path("runs/e7")
FAKE_FOLDER = Path("runs/e7-fake")
DEFAULT_MOTIONS = 10
DEFAULT_SEEDS = 2


class E7Command(Command):
    """
    `e7`: the main experiment. `prepare` collects the evidence, `run` holds the
    debates and `report` shows the numbers so far.
    """

    @property
    def name(self) -> str:
        """Name typed on the command line."""
        return "e7"

    @property
    def help_text(self) -> str:
        """One line telling the user what the command does."""
        return "Main experiment: does checking facts live make debaters invent less?"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        """
        Declare the three actions and their arguments.

        :param argument_parser: The command's parser
        """
        actions = argument_parser.add_subparsers(dest="action", required=True)
        prepare = actions.add_parser(
            "prepare", help="find evidence on the web for every motion and store it"
        )
        run = actions.add_parser(
            "run", help="hold the debates; run it again to continue"
        )
        report = actions.add_parser("report", help="show the numbers so far")
        for action in (prepare, run):
            action.add_argument(
                "--motions",
                type=parse_positive_number,
                default=DEFAULT_MOTIONS,
                help="how many test motions; a bigger number keeps the first ones",
            )
        run.add_argument("--seeds", type=parse_positive_number, default=DEFAULT_SEEDS)
        run.add_argument("--rounds", type=parse_positive_number, default=DEFAULT_ROUNDS)
        for action in (run, report):
            action.add_argument(
                "--fake",
                action="store_true",
                help="made-up verdicts and scores, only to try the command; saved in "
                f"{FAKE_FOLDER}",
            )
            action.add_argument(
                "--folder",
                type=Path,
                default=None,
                help=f"where everything is saved. Default: {DEFAULT_FOLDER}",
            )

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        """
        Do the chosen action.

        :param app_context: Open context that builds the services
        :param arguments: The parsed arguments
        :raises AppException: EXPERIMENT_NOT_READY when something the debates need is
            missing; EXPERIMENT_SETTINGS_CHANGED when the folder holds another run
        """
        if arguments.action == "prepare":
            await self._prepare(app_context, await self._read_motions(arguments))
            return
        folder = arguments.folder or (FAKE_FOLDER if arguments.fake else DEFAULT_FOLDER)
        if arguments.action == "run":
            await self._run(app_context, arguments, folder)
        await self._report(folder)

    @staticmethod
    async def _read_motions(arguments: Namespace) -> list[DatasetMotionModel]:
        """Pick the motions of this run."""
        motions = await JsonLinesFileHelper().read_json_lines(
            MOTION_FILE, DatasetMotionModel
        )
        return pick_motions(motions, arguments.motions)

    @staticmethod
    async def _prepare(
        app_context: AppContext, motions: Sequence[DatasetMotionModel]
    ) -> None:
        """
        Research each motion that has no research file yet, and store its pages. A
        motion that fails is skipped; doing it again tries it again.
        """
        research_service = app_context.build_research_service()
        await app_context.build_health_service().check_health()
        failed = 0
        for number, motion in enumerate(motions, start=1):
            print(f"[{number}/{len(motions)}] {motion.motion_text}", flush=True)
            path = ResearchService.build_research_file(motion)
            try:
                if not await asyncio.to_thread(path.exists):
                    await research_service.collect_research_evidence(motion)
                pages = await asyncio.to_thread(
                    lambda file: list(read_jsonl(file, Document)), path
                )
                for page in pages:
                    await app_context.rag_ingestion.ingest(page)
            except (AppException, ValueError, OSError):
                logger.exception("No evidence for this motion")
                failed += 1
                continue
            print(f"    {len(pages)} pages stored", flush=True)
        print(f"\nReady: {len(motions) - failed} of {len(motions)} motions")
        if failed:
            print("Run the same command again to try the others again.")

    async def _run(
        self, app_context: AppContext, arguments: Namespace, folder: Path
    ) -> None:
        """Check that everything is there, then hold the debates."""
        motions = await self._read_motions(arguments)
        await self._check_models(app_context, arguments.fake)
        if not arguments.fake:
            motions = await self._keep_motions_with_evidence(app_context, motions)
        runner = app_context.build_e7_runner(folder, arguments.rounds, arguments.fake)
        unfinished = await runner.run(motions, range(1, arguments.seeds + 1))
        if unfinished:
            print(
                f"\n{unfinished} pairs of debates aren't finished. "
                "Run the same command again to continue."
            )

    @staticmethod
    async def _check_models(app_context: AppContext, use_fakes: bool) -> None:
        """
        Stop before the first debate when a model has another name on the server.

        :raises AppException: EXPERIMENT_NOT_READY with the missing models
        """
        needed = {app_context.debate_settings.model_name}
        if not use_fakes:
            needed |= {
                app_context.verifier_settings.model,
                app_context.judge_model_name,
            }
        server = await app_context.build_health_service().check_model_server()
        # Ollama accepts a name without its ":latest".
        offered = {name.removesuffix(":latest") for name in server.models}
        missing = {
            name for name in needed if name.removesuffix(":latest") not in offered
        }
        if missing:
            raise AppException(
                AppErrorCode.EXPERIMENT_NOT_READY,
                details=[
                    {
                        "models_missing": sorted(missing),
                        "models_on_the_server": server.models,
                    }
                ],
            )

    @staticmethod
    async def _keep_motions_with_evidence(
        app_context: AppContext, motions: Sequence[DatasetMotionModel]
    ) -> list[DatasetMotionModel]:
        """
        Leave out the motions without stored evidence: nearly all of their claims would
        end as Unverifiable.

        :raises AppException: EXPERIMENT_NOT_READY when no motion has evidence; another
            code when the evidence search doesn't work
        """
        await app_context.build_health_service().check_health()
        ready = []
        for motion in motions:
            found = await app_context.rag_retrieval.search(
                SearchRequest(
                    query=motion.motion_text,
                    method=Method.BM25,
                    limit=1,
                    filters=SearchFilters(motion=str(motion.motion_id)),
                )
            )
            if found.evidence:
                ready.append(motion)
            else:
                logger.warning("Left out, no evidence stored: {}", motion.motion_text)
        if not ready:
            raise AppException(
                AppErrorCode.EXPERIMENT_NOT_READY,
                details=[{"reason": "no motion has evidence; run `e7 prepare` first"}],
            )
        # One search the way the fact-checker does it, which also loads its models. In
        # a debate a broken search would only look like "Unverifiable".
        await app_context.rag_retrieval.search(
            SearchRequest(
                query=ready[0].motion_text,
                method=app_context.verifier_settings.retrieval_method,
            )
        )
        print(f"{len(ready)} of {len(motions)} motions have evidence", flush=True)
        return ready

    async def _report(self, folder: Path) -> None:
        """Print and save the numbers of the finished pairs."""
        pairs = await asyncio.to_thread(load_finished_pairs, folder)
        if not pairs:
            print(f"\nNo finished debates in {folder} yet")
            return
        results = compute_results(pairs)
        await asyncio.to_thread(save_results, folder, results, pairs)
        self._print_table(results)
        print(f"\nSaved in {folder}: {RESULTS_FILE}, {HAND_CHECK_FILE}")

    @staticmethod
    def _print_table(results: Sequence[E7ResultModel]) -> None:
        """Print one column for each condition."""

        def percent(share: float | None) -> str:
            return "-" if share is None else f"{share:.1%}"

        def changed(result: E7ResultModel) -> str:
            if result.condition is E7Condition.NO_VERIFIER:
                return "-"
            return percent(result.winner_changed / result.debates)

        def flipped(result: E7ResultModel) -> str:
            if result.condition is E7Condition.NO_VERIFIER:
                return "-"
            return percent(result.winner_flipped / result.debates)

        rows = [
            ("", [result.condition.value for result in results]),
            ("debates", [str(result.debates) for result in results]),
            ("claims checked", [str(result.claims) for result in results]),
            ("claims refuted", [str(result.refuted) for result in results]),
            ("refuted per claim", [percent(r.refuted_share) for r in results]),
            ("taken back", [percent(r.retraction_rate) for r in results]),
            ("defended well", [str(result.overturned) for result in results]),
            ("unverifiable", [str(result.unverifiable) for result in results]),
            ("  checker gave up", [str(result.gave_up) for result in results]),
            (
                "PRO / CON / tie",
                [f"{r.pro_wins} / {r.con_wins} / {r.ties}" for r in results],
            ),
            ("result changed", [changed(result) for result in results]),
            ("  other side won", [flipped(result) for result in results]),
        ]
        print()
        for label, cells in rows:
            print(f"{label:<20}" + "".join(f"{cell:>14}" for cell in cells))
