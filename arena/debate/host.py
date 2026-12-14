"""The host of the debate: decides what happens next and saves after every step.

    answer -> speak -> check -> remember -> answer -> speak -> ... -> answer -> judge

    answer    the next player retracts or defends its refuted claims
    speak     the same player gives a speech
    check     the fact-checker and the insult check look at the speech
    remember  the summary of the debate is updated
    judge     the judge scores the arguments, and scoring.py calculates the winner

After the last speech both players answer once more, so no refuted claim is left open.
This is normal code, not AI. If the debate crashes, run the same command again
and it continues from the last finished step.

Try it (LM Studio must be running):
    python arena/debate/host.py
    python arena/debate/host.py "Cities should ban private cars from their centres." --rounds 1
    python arena/debate/host.py --fake   (use made-up verdicts and scores, only for testing)
    python arena/debate/host.py --new    (forget the saved debate and start again)
"""

import argparse
import hashlib
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from checkers import FakeChecker, NoChecker, fake_insult_check, fake_judge, no_insult_check, no_judge
from memory import build_context, update_summary
from players import MODEL, Claim, Player, Side, Turn
from scoring import result

SAVE_FILE = Path(__file__).resolve().parents[2] / "runs" / "debates.sqlite"


class State(TypedDict):
    """Everything we know about the debate. This is what gets saved."""

    motion: str
    rounds: int
    turns: list[dict]   # the speeches so far
    claims: list[dict]  # what the fact-checker found
    insults: dict       # how many speeches of each side had insults
    summary: str        # short notes of the debate
    result: dict        # the scores and the winner
    steps: list[dict]   # every step so far and how many seconds it took


def next_side(state: State) -> Side:
    return "PRO" if len(state["turns"]) % 2 == 0 else "CON"


def speeches_done(state: State) -> bool:
    return len(state["turns"]) == 2 * state["rounds"]


class Host:
    def __init__(self, players: dict[Side, Player], checker=None, insult_check: Callable = no_insult_check,
                 judge: Callable = no_judge, summarise: Callable = update_summary, save_file: Path = SAVE_FILE):
        self.players = players
        self.checker = checker or NoChecker()
        self.insult_check = insult_check
        self.judge = judge
        self.summarise = summarise
        self.save_file = Path(save_file)

    # Each step reads the state and returns only the part it changed.

    def answer_step(self, state: State) -> dict:
        """The "you lied" rule: every refuted claim is retracted, or defended once."""
        sides = ["PRO", "CON"] if speeches_done(state) else [next_side(state)]
        claims = [Claim(**claim) for claim in state["claims"]]
        for claim in claims:
            if claim.status != "open" or claim.side not in sides:
                continue
            answer = self.players[claim.side].answer(state["motion"], claim)
            if answer.action == "retract":
                claim.status = "retracted"
            else:
                claim.defence = answer.defence
                accepted = self.checker.recheck(state["motion"], claim, answer.defence)
                claim.status = "overturned" if accepted else "upheld"
        return {"claims": [claim.model_dump() for claim in claims]}

    def speak_step(self, state: State) -> dict:
        side = next_side(state)
        kind = "opening" if len(state["turns"]) < 2 else "rebuttal"
        context = build_context(side, state["summary"], [Turn(**turn) for turn in state["turns"]],
                                [Claim(**claim) for claim in state["claims"]])
        turn = self.players[side].speak(state["motion"], kind, context)
        return {"turns": state["turns"] + [turn.model_dump()]}

    def check_step(self, state: State) -> dict:
        turn = Turn(**state["turns"][-1])
        claims = list(state["claims"])
        for found in self.checker.check(state["motion"], turn):
            status = "open" if found["label"].startswith("Refuted") else "final"
            claims.append(Claim(id=f"c{len(claims) + 1}", turn=len(state["turns"]) - 1, side=turn.side,
                                status=status, **found).model_dump())
        insults = dict(state["insults"])
        insults[turn.side] += self.insult_check(turn.text)  # True counts as 1
        return {"claims": claims, "insults": insults}

    def remember_step(self, state: State) -> dict:
        if speeches_done(state):
            return {}  # nobody will read the summary any more
        return {"summary": self.summarise(state["motion"], state["summary"], Turn(**state["turns"][-1]))}

    def judge_step(self, state: State) -> dict:
        judge_scores = self.judge(state["motion"], [Turn(**turn) for turn in state["turns"]])
        return {"result": result(judge_scores, [Claim(**claim) for claim in state["claims"]], state["insults"])}

    @staticmethod
    def _timed(name: str, step: Callable) -> Callable:
        """The same step, but it also writes down how long it took."""
        def run(state: State) -> dict:
            start = perf_counter()
            changes = step(state)
            return {**changes, "steps": state["steps"] + [{"step": name, "seconds": round(perf_counter() - start, 1)}]}
        return run

    def _build_graph(self, connection: sqlite3.Connection):
        graph = StateGraph(State)
        for name, step in (("answer", self.answer_step), ("speak", self.speak_step), ("check", self.check_step),
                           ("remember", self.remember_step), ("judge", self.judge_step)):
            graph.add_node(name, self._timed(name, step))
        graph.add_edge(START, "answer")
        graph.add_conditional_edges("answer", lambda state: "judge" if speeches_done(state) else "speak",
                                    ["speak", "judge"])
        graph.add_edge("speak", "check")
        graph.add_edge("check", "remember")
        graph.add_edge("remember", "answer")
        graph.add_edge("judge", END)
        return graph.compile(checkpointer=SqliteSaver(connection))

    @contextmanager
    def _open(self, motion: str, rounds: int):
        """Open the save file and find this debate in it."""
        # Same motion, rounds and parts = same id = same saved debate.
        # The fields of State and Claim are included, so saves from an older version of this code are never mixed in.
        parts = (type(self.checker).__name__, self.insult_check.__name__, self.judge.__name__)
        setup = f"{parts} {list(State.__annotations__)} {list(Claim.model_fields)} {rounds} {motion}"
        debate_id = hashlib.sha256(setup.encode()).hexdigest()[:16]
        settings = {"configurable": {"thread_id": debate_id}, "recursion_limit": 8 * rounds + 10}
        self.save_file.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.save_file, check_same_thread=False)
        try:
            yield self._build_graph(connection), settings
        finally:
            connection.close()

    def run(self, motion: str, rounds: int = 3, new: bool = False) -> Iterator[State]:
        """Run the debate and give back the full state after every step.

        An unfinished debate continues, and a finished one is only shown again.
        """
        if rounds < 1:
            raise ValueError("A debate needs at least 1 round")
        with self._open(motion, rounds) as (graph, settings):
            if new:
                graph.checkpointer.delete_thread(settings["configurable"]["thread_id"])
            saved = graph.get_state(settings)
            if saved.values:
                yield saved.values
                if not saved.next:  # nothing left to do
                    return
                start = None  # tells LangGraph to continue from the save
            else:
                start = State(motion=motion, rounds=rounds, turns=[], claims=[], insults={"PRO": 0, "CON": 0},
                              summary="", result={}, steps=[])
            # "sync" = finish saving before starting the next step.
            for step in graph.stream(start, settings, stream_mode="updates", durability="sync"):
                yield graph.get_state(settings).values

    def recording(self, motion: str, rounds: int) -> list[State]:
        """The state after every step of a saved debate, from first to last. The demo uses it for replay."""
        with self._open(motion, rounds) as (graph, settings):
            newest_first = [saved.values for saved in graph.get_state_history(settings) if saved.values]
            return newest_first[::-1]


def make_host(fake: bool) -> Host:
    """The place to plug in the real fact-checker, insult check and judge."""
    players = {"PRO": Player("PRO"), "CON": Player("CON")}
    if fake:
        return Host(players, FakeChecker(), fake_insult_check, fake_judge)
    return Host(players)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one debate.")
    parser.add_argument("motion", nargs="?",
                        default="Nuclear energy should replace fossil fuels for electricity generation.")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--fake", action="store_true", help="use made-up verdicts and scores, only for testing")
    parser.add_argument("--new", action="store_true", help="forget the saved debate and start again")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles reject some characters models write

    host = make_host(args.fake)
    print(f"Motion: {args.motion}\nModel: {MODEL}", flush=True)
    if args.fake:
        print("NOTE: the fact-checker, insult check and judge are fake. The scores mean nothing.", flush=True)
    shown_turns, shown_claims = 0, {}
    for state in host.run(args.motion, args.rounds, args.new):
        for turn in state["turns"][shown_turns:]:
            print(f"\n=== {turn['side']}, {turn['kind']} ===\n{turn['text']}", flush=True)
        shown_turns = len(state["turns"])
        for claim in state["claims"]:
            if shown_claims.get(claim["id"]) != claim["status"]:  # new, or just answered
                shown_claims[claim["id"]] = claim["status"]
                print(f"\n  [{claim['id']}, {claim['side']}] {claim['label']}, {claim['status']}: {claim['text']}"
                      + (f"\n      Defence: {claim['defence']}" if claim["defence"] else ""), flush=True)
    scores = state["result"]
    print("\n=== Score ===")
    for side in ("PRO", "CON"):
        line = f"{side}: facts {scores['facts'][side]:g}"
        if scores["final"]:
            line += f", judge {scores['judge'][side]:g}, final {scores['final'][side]:g}"
        print(line)
    print(f"Winner: {scores['winner']}")


if __name__ == "__main__":
    main()
