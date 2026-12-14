"""Stand-ins for the parts other people build, until the real ones are ready.

The fact-checker (P4) needs two functions:
    check(motion, turn)             the facts found in a speech, each with a text, a label and a reason
    recheck(motion, claim, defence) True if the player's defence is good enough
The insult check (P3) is one function:  text -> True if it contains an insult
The judge (P6) is one function:         motion, turns -> a score from 0 to 100 for each side
                                        It scores only the arguments, so it never sees the refuted claims.
"""

import re

from players import Claim, Turn


class NoChecker:
    """Checks nothing."""

    def check(self, motion: str, turn: Turn) -> list[dict]:
        return []

    def recheck(self, motion: str, claim: Claim, defence: str) -> bool:
        return False


class FakeChecker(NoChecker):
    """Only for testing. Its verdicts mean nothing.

    It calls the first sentence with a number, a study or a report in it false, and accepts any defence with a link.
    """

    def check(self, motion, turn):
        for sentence in re.split(r"(?<=[.!?])\s+", turn.text):
            if re.search(r"\b(study|studies|research|reports?|data)\b|\d", sentence, re.I):
                return [{"text": sentence, "label": "Refuted-major", "reason": "FAKE: no trace of this source."}]
        return []

    def recheck(self, motion, claim, defence):
        return "http" in defence


def no_insult_check(text: str) -> bool:
    return False


def fake_insult_check(text: str) -> bool:
    """Only for testing: looks for a few words."""
    return bool(re.search(r"\b(idiots?|stupid|morons?|liars?)\b", text, re.I))


def no_judge(motion: str, turns: list[Turn]) -> None:
    return None


def fake_judge(motion: str, turns: list[Turn]) -> dict:
    """Only for testing: both sides get the same score, so only the facts decide."""
    return {"PRO": 70, "CON": 70}
