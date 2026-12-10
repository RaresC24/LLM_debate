"""Stand-ins for P4's fact-checker, until the real one is ready.

A checker needs two functions:
    check(motion, turn)             the facts found in a speech, each with a text, a label and a reason
    recheck(motion, claim, defence) True if the player's defence is good enough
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

    It calls the first sentence with a study or a report in it false, and accepts any defence with a link.
    """

    def check(self, motion, turn):
        for sentence in re.split(r"(?<=[.!?])\s+", turn.text):
            if re.search(r"\b(study|studies|research|reports?|data)\b", sentence, re.I):
                return [{"text": sentence, "label": "Refuted-major", "reason": "FAKE: no trace of this source."}]
        return []

    def recheck(self, motion, claim, defence):
        return "http" in defence
