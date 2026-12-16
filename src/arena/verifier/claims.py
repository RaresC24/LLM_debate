from __future__ import annotations

import logging
import re
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from arena.verifier.models import Claim, ClaimKind, Turn

log = logging.getLogger(__name__)

MAX_CLAIMS = 4


class ClaimExtractor(Protocol):
    """Anything with this method is a claim extractor: the regex baseline, the LLM
    one, a fake."""

    async def extract(self, turn: Turn) -> list[Claim]: ...


class RawClaim(BaseModel):
    """A claim as an extractor first finds it, before ranking. Unknown fields are an
    error."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=3)
    kind: ClaimKind
    priority: int = Field(
        ge=1, le=3
    )  # the extractor's own guess; the final one is set below
    named_source: str | None = None


# numbers

_NUM_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    # fractions as percentages, so "a quarter" in a turn grounds "25%" in a claim
    "half": "50",
    "halved": "50",
    "halve": "50",
    "quarter": "25",
    "tenth": "10",
}
_NUMBER = re.compile(
    r"\d|\b(?:"
    + "|".join(_NUM_WORDS)
    + r"|hundreds|thousands|millions?|billions?|trillions?"
    r"|twice|double[sd]?|triple[sd]?|tenfold|percent|dozens?)\b",
    re.IGNORECASE,
)
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")


def has_number(text: str) -> bool:
    """A digit, or a number word such as "three", "twice", "percent" or "million"."""
    return bool(_NUMBER.search(text))


def _numbers(text: str) -> set[str]:
    """The numbers in a text, as digits: "1,200" -> "1200", "three" -> "3"."""
    nums = {n.replace(",", "") for n in _DIGITS.findall(text)}
    words = set(re.findall(r"[a-z]+", text.lower()))
    return nums | {digits for word, digits in _NUM_WORDS.items() if word in words}


# grounding: an extractor must not invent claims that are not in the turn

_STOP = {
    "that",
    "this",
    "with",
    "from",
    "have",
    "than",
    "were",
    "been",
    "they",
    "their",
    "there",
    "which",
    "about",
    "into",
    "more",
    "most",
    "also",
    "such",
    "will",
    "would",
    "should",
    "could",
    "these",
    "those",
    "some",
    "only",
    "over",
    "when",
    "what",
}


def _stems(text: str) -> set[str]:
    """Content words cut to 5 letters, so "France" and "France's" match. Short and
    common words are left out."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w[:5] for w in words if len(w) > 3 and w not in _STOP}


def is_grounded(claim_text: str, turn_text: str, min_overlap: float = 0.5) -> bool:
    """True if every number in the claim is in the turn, and at least half of its
    content words are. Rewording passes; an invented claim or a changed number
    does not."""
    if not _numbers(claim_text) <= _numbers(turn_text):
        return False
    words = _stems(claim_text)
    if not words:
        return False
    return len(words & _stems(turn_text)) / len(words) >= min_overlap


# ranking

_NO_SOURCE = {"", "none", "null", "n/a", "na", "unknown", "-", "no source"}


def clean_source(source: str | None) -> str | None:
    """The named source without outer spaces, or None if it is blank or a
    placeholder."""
    if source is None:
        return None
    source = source.strip()
    return None if source.lower() in _NO_SOURCE else source


def _norm(text: str) -> str:
    """Lowercase, punctuation removed: the key used to spot duplicate claims."""
    return re.sub(r"\W+", " ", text.lower()).strip()


def _final_priority(rc: RawClaim, specific: bool) -> int:
    """1 = check first. A fixed rule, so the order never rests on the extractor's
    guess."""
    if rc.kind is ClaimKind.PREDICTION:
        return 3
    if specific:
        return 1
    return max(rc.priority, 2)


def select_claims(
    raw: list[RawClaim], turn: Turn, max_claims: int = MAX_CLAIMS
) -> list[Claim]:
    """Drop opinions, duplicates and ungrounded claims, rank the rest, keep the best
    `max_claims`, and turn them into Claims with ids and a final priority."""
    seen: set[str] = set()
    kept = []
    for i, rc in enumerate(raw):
        if rc.kind is ClaimKind.OPINION:
            continue
        key = _norm(rc.text)
        if not key or key in seen:
            continue
        if not is_grounded(rc.text, turn.text):
            log.warning("dropped ungrounded claim in %s: %r", turn.turn_id, rc.text)
            continue
        seen.add(key)
        num = has_number(rc.text)
        source = clean_source(rc.named_source)
        specific = num or source is not None
        sort_key = (
            rc.kind is ClaimKind.PREDICTION,  # facts first, predictions last
            not specific,  # then claims with a number or a named source
            rc.priority,  # then the extractor's own priority
            i,  # then the speaker's order
        )
        kept.append((sort_key, rc, num, source, specific))
    kept.sort(key=lambda item: item[0])

    return [
        Claim(
            claim_id=f"{turn.turn_id}-c{n}",
            turn_id=turn.turn_id,
            text=rc.text.strip(),
            kind=rc.kind,
            priority=_final_priority(rc, specific),
            has_number=num,
            named_source=source,
        )
        for n, (_, rc, num, source, specific) in enumerate(kept[:max_claims], start=1)
    ]
