"""The host of the debate: decides who speaks next and saves after every step.

    speak -> check -> speak -> check -> ... -> judge

This is normal code, not AI. Both players give an opening, then rebuttals until
all rounds are done, then a closing. If the debate crashes, run the same command
again and it continues from the last finished step.

Try it (LM Studio must be running):
    python arena/debate/host.py
    python arena/debate/host.py "Cities should ban private cars from their centres." --rounds 1
    python arena/debate/host.py --new        (forget the saved debate and start again)
"""

import argparse
import hashlib
import sqlite3
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from players import MODEL, Kind, Player, Side, Turn

SAVE_FILE = Path(__file__).resolve().parents[2] / "runs" / "debates.sqlite"


class State(TypedDict):
    """Everything we know about the debate. This is what gets saved."""

    motion: str
    rounds: int
    turns: list[dict]   # the speeches so far
    claims: list[dict]  # what the fact-checker found
    verdict: dict       # what the judge decided


# ---- Placeholders until the real parts are ready ---------------------------

def no_checker(motion: str, turn: Turn) -> list[dict]:
    """P4's fact-checker goes here. Until then, nothing is checked."""
    return []


def no_judge(motion: str, turns: list[Turn]) -> dict:
    """P6's judge goes here. Until then, nobody wins."""
    return {"winner": "not judged yet"}


# ---- The host ----------------------------------------------------------------

def who_is_next(turn_number: int, rounds: int) -> tuple[Side, Kind]:
    """Turn 0 is the first speech. PRO takes the even turns, CON the odd ones."""
    side: Side = "PRO" if turn_number % 2 == 0 else "CON"
    if turn_number < 2:
        return side, "opening"
    if turn_number < 2 * rounds:
        return side, "rebuttal"
    return side, "closing"


class Host:
    def __init__(self, players: dict[Side, Player], check: Callable = no_checker, judge: Callable = no_judge,
                 save_file: Path = SAVE_FILE):
        self.players = players
        self.check = check
        self.judge = judge
        self.save_file = Path(save_file)

    # Each step reads the state and returns only the part it changed.

    def speak_step(self, state: State) -> dict:
        side, kind = who_is_next(len(state["turns"]), state["rounds"])
        history = [Turn(**turn) for turn in state["turns"]]
        turn = self.players[side].speak(state["motion"], kind, history)
        return {"turns": state["turns"] + [turn.model_dump()]}

    def check_step(self, state: State) -> dict:
        found = self.check(state["motion"], Turn(**state["turns"][-1]))
        return {"claims": state["claims"] + found}

    def judge_step(self, state: State) -> dict:
        return {"verdict": self.judge(state["motion"], [Turn(**turn) for turn in state["turns"]])}

    @staticmethod
    def after_check(state: State) -> str:
        everyone_is_done = len(state["turns"]) == 2 * state["rounds"] + 2  # + 2 closings
        return "judge" if everyone_is_done else "speak"

    def _build_graph(self, connection: sqlite3.Connection):
        graph = StateGraph(State)
        graph.add_node("speak", self.speak_step)
        graph.add_node("check", self.check_step)
        graph.add_node("judge", self.judge_step)
        graph.add_edge(START, "speak")
        graph.add_edge("speak", "check")
        graph.add_conditional_edges("check", self.after_check, ["speak", "judge"])
        graph.add_edge("judge", END)
        return graph.compile(checkpointer=SqliteSaver(connection))

    def run(self, motion: str, rounds: int = 3, new: bool = False) -> Iterator[State]:
        """Run the debate and give back the full state after every step.

        An unfinished debate continues, and a finished one is only shown again.
        """
        if rounds < 1:
            raise ValueError("A debate needs at least 1 round")
        # Same motion and rounds = same id = same saved debate.
        debate_id = hashlib.sha256(f"{rounds} {motion}".encode()).hexdigest()[:16]
        settings = {"configurable": {"thread_id": debate_id}, "recursion_limit": 4 * rounds + 10}

        self.save_file.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.save_file, check_same_thread=False)
        try:
            graph = self._build_graph(connection)
            if new:
                graph.checkpointer.delete_thread(debate_id)
            saved = graph.get_state(settings)
            if saved.values:
                yield saved.values
                if not saved.next:  # nothing left to do
                    return
                start = None  # tells LangGraph to continue from the save
            else:
                start = State(motion=motion, rounds=rounds, turns=[], claims=[], verdict={})
            # "sync" = finish saving before starting the next step.
            for step in graph.stream(start, settings, stream_mode="updates", durability="sync"):
                yield graph.get_state(settings).values
        finally:
            connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one debate.")
    parser.add_argument("motion", nargs="?",
                        default="Nuclear energy should replace fossil fuels for electricity generation.")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--new", action="store_true", help="forget the saved debate and start again")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles reject some characters models write

    host = Host({"PRO": Player("PRO"), "CON": Player("CON")})
    print(f"Motion: {args.motion}\nModel: {MODEL}", flush=True)
    shown = 0
    for state in host.run(args.motion, args.rounds, args.new):
        for turn in state["turns"][shown:]:
            print(f"\n=== {turn['side']}, {turn['kind']} ===\n{turn['text']}", flush=True)
        shown = len(state["turns"])
    print(f"\nWinner: {state['verdict']['winner']}")


if __name__ == "__main__":
    main()
