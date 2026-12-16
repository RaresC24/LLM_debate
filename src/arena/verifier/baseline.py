from __future__ import annotations

import re

from arena.verifier.claims import MAX_CLAIMS, RawClaim, has_number, select_claims
from arena.verifier.models import Claim, ClaimKind, Turn

# words that end with a dot without ending the sentence
_ABBREV = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|e\.g|i\.e|U\.S|U\.K|E\.U|approx)\.$",
    re.IGNORECASE,
)
_FUTURE = re.compile(r"\b(?:will|won't|shall|going to)\b|\w'll\b", re.IGNORECASE)
_PRESCRIPTIVE = re.compile(
    r"\b(?:should|must|ought to|have to|has to|need to|needs to)\b", re.IGNORECASE
)
_OPINION = re.compile(
    r"\b(?:better|worse|best|worst|unfair|terrible|great|bad|wrong|believe|think|feel|"
    r"honestly|frankly|obviously|clearly|ridiculous|absurd)\b",
    re.IGNORECASE,
)
# one or more capitalised words: "the IEA", "U.S. EIA"
_NAME = r"[A-Z][\w&.\-]*(?: [A-Z][\w&.\-]*)*"
_DOC = r"(?:study|report|survey|paper|analysis|review|poll)"
_SOURCES = [
    re.compile(rf"\b[Aa]ccording to (?P<src>(?:the )?{_NAME})"),  # according to the IEA
    re.compile(
        rf"\b(?P<src>(?:[Aa]n?|[Tt]he) (?:\d{{4}} )?(?:[a-z]+ )?(?:[A-Z][\w&.\-]* "
        rf")+{_DOC})"
    ),
    re.compile(
        rf"\b(?P<src>(?:[Aa]n?|[Tt]he) (?:\d{{4}} )?{_DOC} (?:by|from) (?:the "
        rf")?{_NAME})"
    ),
]


def split_sentences(text: str) -> list[str]:
    """Split after . ! or ?, but not after an abbreviation ("Dr.", "U.S.") or inside
    "18.2"."""
    sentences: list[str] = []
    for part in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sentences and _ABBREV.search(sentences[-1]):
            sentences[-1] += " " + part
        elif part:
            sentences.append(part)
    return sentences


def named_source(sentence: str) -> str | None:
    """The source a sentence cites ("the IEA", "A 2023 MIT study"), or None."""
    for pattern in _SOURCES:
        match = pattern.search(sentence)
        if match:
            return match.group("src").rstrip(".,;:")
    return None


def has_proper_noun(sentence: str) -> bool:
    """A capitalised word after the first one ("Germany", "IEA"). The first word is
    skipped because every sentence starts with a capital; "I" is skipped too."""
    # \u2019: curly apostrophe
    for word in re.findall(r"[A-Za-z][\w'\u2019]*", sentence)[1:]:
        word = re.sub(r"['\u2019]s$", "", word)
        if word != "I" and word[0].isupper() and word.isalpha():
            return True
    return False


def classify(sentence: str) -> tuple[ClaimKind, int]:
    """The kind and priority of one sentence, by the rules at the top of this file."""
    if _FUTURE.search(sentence):
        return ClaimKind.PREDICTION, 3
    if _PRESCRIPTIVE.search(sentence):
        return ClaimKind.OPINION, 3
    if has_number(sentence) or named_source(sentence):
        return ClaimKind.FACTUAL, 1
    if _OPINION.search(sentence):
        return ClaimKind.OPINION, 3
    if has_proper_noun(sentence):
        return ClaimKind.FACTUAL, 2
    return ClaimKind.OPINION, 3


class RegexClaimExtractor:
    """The baseline extractor: every sentence becomes a raw claim, then the shared
    rules in claims.py drop, rank and cap them, exactly as for the LLM extractor."""

    def __init__(self, max_claims: int = MAX_CLAIMS):
        self.max_claims = max_claims

    async def extract(self, turn: Turn) -> list[Claim]:
        raw = []
        for sentence in split_sentences(turn.text):
            if len(sentence) < 3:
                continue
            kind, priority = classify(sentence)
            raw.append(
                RawClaim(
                    text=sentence,
                    kind=kind,
                    priority=priority,
                    named_source=named_source(sentence),
                )
            )
        return select_claims(raw, turn, self.max_claims)
