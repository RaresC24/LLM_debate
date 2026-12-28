import hashlib
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from arena.debate.checkers import DebateJudge, FactChecker, InsultChecker
from arena.debate.memory import MemoryStrategy, build_context
from arena.debate.models import (
    AnswerReplyModel,
    CheckedClaimModel,
    Side,
    SpeechKind,
    TurnModel,
)
from arena.debate.scoring import score_debate


class DebateState(TypedDict):
    """Everything known about a debate, as plain JSON values. This is what is saved."""

    motion: str
    rounds: int
    turns: list[dict[str, Any]]  # the speeches so far
    claims: list[dict[str, Any]]  # what the fact-checker found
    insults: dict[Side, int]  # how many speeches of each side had insults
    summary: str  # short notes of the debate
    result: dict[str, Any]  # the scores and the winner; empty until the end
    steps: list[dict[str, Any]]  # every step so far and the seconds it took


class DebateStep(Protocol):
    """One step: reads the state and returns only the part it changed."""

    async def __call__(self, state: DebateState) -> dict[str, Any]:
        """Do the step."""
        ...


class DebatePlayer(Protocol):
    """Anything that can debate: a `Player`, or a pretend one in the tests."""

    async def speak(self, motion: str, kind: SpeechKind, context: str) -> TurnModel:
        """Write one speech."""
        ...

    async def answer(self, motion: str, claim: CheckedClaimModel) -> AnswerReplyModel:
        """Retract or defend one refuted claim."""
        ...


class DebateHost:
    """
    Runs a debate: decides what happens next and saves after every step.

        answer -> speak -> check -> remember -> answer -> ... -> answer -> judge

    The next player first answers for its refuted claims and then speaks; the speech
    is checked and added to the summary. After the last speech both players answer
    once more, so no refuted claim is left open. The order is plain code (a LangGraph
    workflow); no model decides it.
    """

    def __init__(
        self,
        players: Mapping[Side, DebatePlayer],
        memory: MemoryStrategy,
        fact_checker: FactChecker,
        insult_checker: InsultChecker,
        judge: DebateJudge,
        save_file: Path,
        run_label: str = "",
    ) -> None:
        """
        :param players: The player of each side
        :param memory: Decides what the players remember
        :param fact_checker: Checks every speech, and every defence
        :param insult_checker: Looks for insults in every speech
        :param judge: Scores the arguments at the end
        :param save_file: SQLite file the debates are saved in
        :param run_label: Keeps debates apart that only differ in this, e.g. the seed
        """
        self._players = players
        self._memory = memory
        self._fact_checker = fact_checker
        self._insult_checker = insult_checker
        self._judge = judge
        self._save_file = save_file
        self._run_label = run_label

    async def run(
        self, motion: str, rounds: int, new: bool = False
    ) -> AsyncGenerator[DebateState, None]:
        """
        Run a debate and give back the full state after every step.

        An unfinished debate continues from its last saved step, and a finished one is
        only shown again.

        :param motion: The motion debated
        :param rounds: How many speeches each side gives, 1 or more
        :param new: Forget the saved debate and start again
        :return: The state after every step
        :raises ValueError: when there are no rounds
        :raises AppException: when a step fails; the steps before it stay saved
        """
        if rounds < 1:
            raise ValueError("A debate needs at least 1 round")
        async with self._open(motion, rounds) as (graph, saver, config):
            if new:
                await saver.adelete_thread(self._build_debate_id(motion, rounds))
            saved = await graph.aget_state(config)
            # None tells LangGraph to continue from the save.
            start: DebateState | None = None
            if saved.values:
                yield saved.values  # pyright: ignore[reportReturnType]
                if not saved.next:
                    return
            else:
                start = DebateState(
                    motion=motion,
                    rounds=rounds,
                    turns=[],
                    claims=[],
                    insults={"PRO": 0, "CON": 0},
                    summary="",
                    result={},
                    steps=[],
                )
            # "sync" finishes saving before the next step starts.
            async for _ in graph.astream(
                start, config, stream_mode="updates", durability="sync"
            ):
                yield (await graph.aget_state(config)).values  # pyright: ignore[reportReturnType]

    async def load_recording(self, motion: str, rounds: int) -> list[DebateState]:
        """
        Load the state after every step of a saved debate, to replay it.

        :param motion: The motion debated
        :param rounds: How many speeches each side gave
        :return: The states, oldest first
        """
        async with self._open(motion, rounds) as (graph, _, config):
            newest_first = [
                saved.values
                async for saved in graph.aget_state_history(config)
                if saved.values
            ]
        return newest_first[::-1]  # pyright: ignore[reportReturnType]

    async def _answer(self, state: DebateState) -> dict[str, Any]:
        """The next player retracts, or defends once, each of its refuted claims."""
        sides = (
            ["PRO", "CON"]
            if self._is_every_speech_done(state)
            else [self._get_next_side(state)]
        )
        claims = self._load_claims(state)
        for claim in claims:
            if claim.status != "open" or claim.side not in sides:
                continue
            answer = await self._players[claim.side].answer(state["motion"], claim)
            if answer.action == "retract":
                claim.status = "retracted"
                continue
            claim.defence = answer.defence
            is_accepted = await self._fact_checker.recheck(
                state["motion"], claim, answer.defence
            )
            claim.status = "overturned" if is_accepted else "upheld"
        return {"claims": [claim.model_dump() for claim in claims]}

    async def _speak(self, state: DebateState) -> dict[str, Any]:
        """The next player gives a speech."""
        side = self._get_next_side(state)
        context = build_context(
            self._memory,
            side,
            state["summary"],
            self._load_turns(state),
            self._load_claims(state),
        )
        turn = await self._players[side].speak(
            state["motion"],
            "opening" if len(state["turns"]) < 2 else "rebuttal",
            context,
        )
        return {"turns": [*state["turns"], turn.model_dump()]}

    async def _check(self, state: DebateState) -> dict[str, Any]:
        """Check the facts of the newest speech, and look for insults."""
        turn = self._load_turns(state)[-1]
        claims = self._load_claims(state)
        for found in await self._fact_checker.check(state["motion"], turn):
            claims.append(
                CheckedClaimModel(
                    **found.model_dump(),
                    id=f"c{len(claims) + 1}",
                    turn=len(state["turns"]) - 1,
                    side=turn.side,
                    status="open" if found.is_refuted else "final",
                )
            )
        insults = dict(state["insults"])
        if await self._insult_checker.has_insult(turn.text):
            insults[turn.side] += 1
        return {"claims": [claim.model_dump() for claim in claims], "insults": insults}

    async def _remember(self, state: DebateState) -> dict[str, Any]:
        """Add the newest speech to the summary, unless nobody will read it."""
        if self._is_every_speech_done(state):
            return {}
        summary = await self._memory.update_summary(
            state["motion"], state["summary"], self._load_turns(state)[-1]
        )
        return {"summary": summary}

    async def _decide(self, state: DebateState) -> dict[str, Any]:
        """
        The judge scores the arguments, plain code computes the winner, and only then
        the judge reads the fact-checks and sums up the debate.
        """
        turns, claims = self._load_turns(state), self._load_claims(state)
        judge_scores = await self._judge.score(state["motion"], turns)
        debate_score_model = score_debate(judge_scores, claims, state["insults"])
        if judge_scores is not None:
            debate_score_model.summary = await self._judge.summarize(
                state["motion"], turns, claims, debate_score_model
            )
        return {"result": debate_score_model.model_dump()}

    @staticmethod
    def _load_turns(state: DebateState) -> list[TurnModel]:
        """Read the speeches of a saved state."""
        return [TurnModel(**turn) for turn in state["turns"]]

    @staticmethod
    def _load_claims(state: DebateState) -> list[CheckedClaimModel]:
        """Read the checked claims of a saved state."""
        return [CheckedClaimModel(**claim) for claim in state["claims"]]

    @staticmethod
    def _get_next_side(state: DebateState) -> Side:
        """PRO gives the first speech, then the sides take turns."""
        return "PRO" if len(state["turns"]) % 2 == 0 else "CON"

    @staticmethod
    def _is_every_speech_done(state: DebateState) -> bool:
        """Whether both sides gave all their speeches."""
        return len(state["turns"]) == 2 * state["rounds"]

    @staticmethod
    def _time_step(name: str, step: DebateStep) -> DebateStep:
        """Wrap a step so it also records how long it took."""

        async def run_step(state: DebateState) -> dict[str, Any]:
            started_at = perf_counter()
            changes = await step(state)
            seconds = round(perf_counter() - started_at, 1)
            return {
                **changes,
                "steps": [*state["steps"], {"step": name, "seconds": seconds}],
            }

        return run_step

    def _build_graph(self, saver: AsyncSqliteSaver) -> CompiledStateGraph:
        """Connect the steps; LangGraph runs them and saves after each one."""
        graph = StateGraph(DebateState)
        for name, step in (
            ("answer", self._answer),
            ("speak", self._speak),
            ("check", self._check),
            ("remember", self._remember),
            ("judge", self._decide),
        ):
            graph.add_node(name, self._time_step(name, step))
        graph.add_edge(START, "answer")
        graph.add_conditional_edges(
            "answer",
            lambda state: "judge" if self._is_every_speech_done(state) else "speak",
            ["speak", "judge"],
        )
        graph.add_edge("speak", "check")
        graph.add_edge("check", "remember")
        graph.add_edge("remember", "answer")
        graph.add_edge("judge", END)
        return graph.compile(checkpointer=saver)

    def _build_debate_id(self, motion: str, rounds: int) -> str:
        """
        Name the saved debate: the same motion, rounds and parts give the same one.

        The saved fields count too, so saves of an older version are never mixed in.
        """
        setup = (
            [
                type(part).__name__
                for part in (
                    self._memory,
                    self._fact_checker,
                    self._insult_checker,
                    self._judge,
                )
            ],
            list(DebateState.__annotations__),
            list(CheckedClaimModel.model_fields),
            rounds,
            motion,
            self._run_label,
        )
        return hashlib.sha256(repr(setup).encode()).hexdigest()[:16]

    @asynccontextmanager
    async def _open(
        self, motion: str, rounds: int
    ) -> AsyncIterator[tuple[CompiledStateGraph, AsyncSqliteSaver, RunnableConfig]]:
        """Open the save file and point LangGraph at this debate."""
        config: RunnableConfig = {
            "configurable": {"thread_id": self._build_debate_id(motion, rounds)},
            "recursion_limit": 8 * rounds + 10,
        }
        self._save_file.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncSqliteSaver.from_conn_string(str(self._save_file)) as saver:
            yield self._build_graph(saver), saver, config
