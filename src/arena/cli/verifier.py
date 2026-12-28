import asyncio
import io
import json
import sys
import time
from argparse import ArgumentParser, BooleanOptionalAction, Namespace
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.verifier.models import Claim, ClaimKind, Side, Turn
from arena.verifier.tools import ToolBox

METHODS = ("agent", "fixed", "nli")
CLI_DEBATE = "cli"  # the debate id of a turn or claim typed on the command line


@dataclass(frozen=True)
class _Options:
    """The verifier settings, with this run's command-line overrides."""

    model: str
    think: bool
    budget: int
    samples: int


class VerifierCommand(Command):
    """Try verifier C by hand: extract the claims of a turn, check a claim, verify a
    turn, recheck a refuted claim against a defence, or run golden set G3."""

    @property
    def name(self) -> str:
        return "verifier"

    @property
    def help_text(self) -> str:
        return "Extract and check debate claims with verifier C"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        actions = argument_parser.add_subparsers(dest="action", required=True)
        extract = actions.add_parser("extract", help="Extract the claims of one turn")
        extract.add_argument("text")
        extract.add_argument("--side", choices=list(Side), default=Side.PRO)
        extract.add_argument(
            "--baseline", action="store_true", help="The regex baseline, no model"
        )
        self._add_model_options(extract)
        check = actions.add_parser("check", help="Check one claim")
        check.add_argument("text")
        self._add_checker_options(check)
        verify = actions.add_parser(
            "verify", help="Verify a turn: extract its claims, check each one"
        )
        verify.add_argument("text")
        verify.add_argument("--side", choices=list(Side), default=Side.PRO)
        self._add_checker_options(verify)
        recheck = actions.add_parser(
            "recheck", help="Check a claim, then recheck it against a defence"
        )
        recheck.add_argument("text")
        recheck.add_argument(
            "--defence", required=True, help="The debater's defence, e.g. with a URL"
        )
        recheck.add_argument("--source", help="The source the claim cites, if any")
        self._add_model_options(recheck)
        self._add_limit_options(recheck)
        self._add_tool_options(recheck)
        golden = actions.add_parser(
            "g3", help="Run golden set G3: are planted false claims refuted?"
        )
        golden.add_argument("--limit", type=int, help="Only the first N debates")
        golden.add_argument("--output", type=Path, help="Write the rows as JSON")
        golden.add_argument("--method", choices=METHODS, default="agent")
        self._add_model_options(golden)
        self._add_limit_options(golden)

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        if isinstance(sys.stdout, io.TextIOWrapper):
            # web pages hold characters a Windows console can't show ("CO\u2082"):
            # print them as "?" rather than crash on them
            sys.stdout.reconfigure(errors="replace")
        options = self._resolve(app_context, arguments)
        if arguments.action == "extract":
            await self._extract(app_context, arguments, options)
        elif arguments.action == "g3":
            await self._golden(app_context, arguments, options)
        else:
            async with self._tools(app_context, arguments) as tools:
                if arguments.action == "check":
                    await self._check(app_context, arguments, options, tools)
                elif arguments.action == "verify":
                    await self._verify(app_context, arguments, options, tools)
                else:
                    await self._recheck(app_context, arguments, options, tools)

    # ---- options ----

    @staticmethod
    def _add_model_options(parser: ArgumentParser) -> None:
        parser.add_argument("--model", help="Instead of VERIFIER__MODEL")
        parser.add_argument(
            "--think",
            action=BooleanOptionalAction,
            help="Let the model reason first (instead of VERIFIER__THINK)",
        )

    @staticmethod
    def _add_limit_options(parser: ArgumentParser) -> None:
        parser.add_argument(
            "--budget", type=int, help="Tool calls per claim (VERIFIER__MAX_TOOL_CALLS)"
        )
        parser.add_argument(
            "--samples", type=int, help="Verdict samples to vote on (VERIFIER__SAMPLES)"
        )

    @staticmethod
    def _add_tool_options(parser: ArgumentParser) -> None:
        parser.add_argument(
            "--tools",
            choices=("mcp", "fake"),
            default="mcp",
            help="The debate-tools server (P2's evidence, the web, the ledger) or the "
            "test passages",
        )
        parser.add_argument(
            "--motion", help="Search only this motion's evidence, and ingest into it"
        )

    def _add_checker_options(self, parser: ArgumentParser) -> None:
        parser.add_argument(
            "--method",
            choices=METHODS,
            default="agent",
            help="The agent, or a baseline: the fixed pipeline or NLI (DeBERTa)",
        )
        self._add_model_options(parser)
        self._add_limit_options(parser)
        self._add_tool_options(parser)

    @staticmethod
    def _resolve(app_context: AppContext, arguments: Namespace) -> _Options:
        settings = app_context.verifier_settings
        think = getattr(arguments, "think", None)
        return _Options(
            model=getattr(arguments, "model", None) or settings.model,
            think=settings.think if think is None else think,
            budget=getattr(arguments, "budget", None) or settings.max_tool_calls,
            samples=getattr(arguments, "samples", None) or settings.samples,
        )

    @staticmethod
    @asynccontextmanager
    async def _tools(
        app_context: AppContext, arguments: Namespace
    ) -> AsyncIterator[ToolBox]:
        if arguments.tools == "fake":
            from arena.verifier.fakes import fake_toolbox

            # the CLI plays the orchestrator's part and allows writes
            yield fake_toolbox(ingest_token="cli")
            return
        from arena.verifier.mcp_tools import open_mcp_tools

        method = app_context.verifier_settings.retrieval_method
        async with open_mcp_tools(
            app_context,
            method,
            debate_id=CLI_DEBATE,
            motion=arguments.motion,
            # the CLI plays the orchestrator's part and signs the writes it allows;
            # without POLICY__WRITE_TOKEN_SECRET the server refuses them
            write_tokens=app_context.build_write_token_service().mint,
        ) as tools:
            yield tools

    @staticmethod
    def _checker(
        app_context: AppContext, method: str, options: _Options, tools: ToolBox
    ):
        if method == "nli":
            from arena.verifier.nli import DebertaNLI, NLIBaseline

            return NLIBaseline(DebertaNLI(), tools)
        backend = app_context.build_verifier_backend(options.model)
        if method == "fixed":
            from arena.verifier.fixed import FixedPipeline

            return FixedPipeline(backend, tools, think=options.think)
        return VerifierCommand._agent(app_context, options, tools)

    @staticmethod
    def _agent(app_context: AppContext, options: _Options, tools: ToolBox):
        from arena.verifier.agent import ClaimAgent

        return ClaimAgent(
            app_context.build_verifier_backend(options.model),
            tools,
            max_calls=options.budget,
            think=options.think,
            samples=options.samples,
        )

    @staticmethod
    def _extractor(app_context: AppContext, options: _Options):
        from arena.verifier.baseline import RegexClaimExtractor
        from arena.verifier.extract import LLMClaimExtractor

        return LLMClaimExtractor(
            app_context.build_verifier_backend(options.model),
            think=options.think,
            fallback=RegexClaimExtractor(),
        )

    # ---- actions ----

    async def _extract(
        self, app_context: AppContext, arguments: Namespace, options: _Options
    ) -> None:
        from arena.verifier.baseline import RegexClaimExtractor

        extractor = (
            RegexClaimExtractor()
            if arguments.baseline
            else self._extractor(app_context, options)
        )
        start = time.perf_counter()
        claims = await extractor.extract(_turn(arguments.text, arguments.side))
        seconds = time.perf_counter() - start
        for claim in claims:
            print(json.dumps(claim.model_dump(mode="json"), ensure_ascii=False))
        note = (
            " (the model failed, so the baseline answered)"
            if getattr(extractor, "used_fallback", False)
            else ""
        )
        print(f"-- {len(claims)} claims in {seconds:.1f}s{note}")

    async def _check(
        self,
        app_context: AppContext,
        arguments: Namespace,
        options: _Options,
        tools: ToolBox,
    ) -> None:
        checker = self._checker(app_context, arguments.method, options, tools)
        start = time.perf_counter()
        run = await checker.check(_claim(arguments.text))
        seconds = time.perf_counter() - start
        for n, call in enumerate(run.calls, start=1):
            outcome = "ok" if call.ok else f"error: {call.error}"
            arguments_json = json.dumps(call.args, ensure_ascii=False)
            print(f"[{n}] {call.tool} {arguments_json} -> {outcome}")
        print(json.dumps(run.verdict.model_dump(mode="json"), ensure_ascii=False))
        for part in run.parts:
            votes = ", ".join(v.value for v in part.votes) or "none"
            print(
                f"   part {part.verdict.claim_id}: {part.verdict.label.value} "
                f"(votes: {votes})"
            )
        votes = f", votes: {', '.join(v.value for v in run.votes)}" if run.votes else ""
        print(
            f"-- {len(run.calls)} tool calls in {seconds:.1f}s ({arguments.method}, "
            f"route: {run.route}{votes})"
        )

    async def _verify(
        self,
        app_context: AppContext,
        arguments: Namespace,
        options: _Options,
        tools: ToolBox,
    ) -> None:
        from arena.verifier.verifier import Verifier

        verifier = Verifier(
            self._extractor(app_context, options),
            self._checker(app_context, arguments.method, options, tools),
        )
        start = time.perf_counter()
        verdicts = await verifier.verify_turn(_turn(arguments.text, arguments.side))
        seconds = time.perf_counter() - start
        for claim, run in zip(verifier.last_claims, verifier.last_runs, strict=True):
            v = run.verdict
            print(
                f"{claim.claim_id} [{claim.kind.value}, p{claim.priority}] {claim.text}"
            )
            print(
                f"   -> {v.label.value} via {run.route}, {len(run.calls)} tool calls, "
                f"confidence {v.confidence}: {v.rationale}"
            )
            for quote, url in zip(v.quotes, v.urls, strict=False):
                print(f'      "{quote}" {url}')
        print(f"-- {len(verdicts)} verdicts in {seconds:.1f}s ({arguments.method})")

    async def _recheck(
        self,
        app_context: AppContext,
        arguments: Namespace,
        options: _Options,
        tools: ToolBox,
    ) -> None:
        from arena.verifier.feedback import correction
        from arena.verifier.recheck import recheck

        claim = _claim(arguments.text, arguments.source)
        agent = self._agent(app_context, options, tools)
        first = (await agent.check(claim)).verdict
        print(f"check:   {first.label.value} ({first.confidence}): {first.rationale}")
        fix = correction(_turn(arguments.text, Side.PRO), claim, first)
        if fix is not None:
            print(f"shown:   {fix.text}")
        result = await recheck(agent, claim, first, arguments.defence)
        print(f"recheck: {result.outcome}: {result.message}")

    async def _golden(
        self, app_context: AppContext, arguments: Namespace, options: _Options
    ) -> None:
        from arena.verifier.g3 import evaluate, g3_toolbox, load_g3
        from arena.verifier.verifier import Verifier

        verifier = Verifier(
            self._extractor(app_context, options),
            self._checker(app_context, arguments.method, options, g3_toolbox()),
        )

        def progress(debate, report):
            rows = [r for r in report.rows if r.debate_id == debate.debate_id]
            hits = sum(r.detected for r in rows if r.planted)
            planted = sum(r.planted for r in rows)
            print(f"{debate.debate_id}: {hits} of {planted} planted claims refuted")

        report = await evaluate(verifier, load_g3()[: arguments.limit], progress)
        m = report.metrics()
        print(
            f"-- detection recall {m['detection_recall']} on {m['planted']} planted "
            f"claims ({arguments.method}), false alarms {m['false_alarms']} on "
            f"{m['true']} true claims, {m['seconds']}s"
        )
        for kind, recall in m["recall_by_type"].items():
            print(f"   {kind:20} {recall}")
        print(
            f"   extracted {m['extracted']}, exact label {m['exact_label']}, "
            f"true claims supported {m['true_supported']}"
        )
        if arguments.output:
            await asyncio.to_thread(
                arguments.output.write_text, report.to_json(), encoding="utf-8"
            )
            print(f"-- written to {arguments.output}")


def _turn(text: str, side: Side) -> Turn:
    return Turn(
        debate_id=CLI_DEBATE, turn_id="t1", speaker="A", side=side, round=1, text=text
    )


def _claim(text: str, source: str | None = None) -> Claim:
    return Claim(
        claim_id="t1-c1",
        turn_id="t1",
        text=text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source=source,
    )
