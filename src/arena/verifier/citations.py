from __future__ import annotations

import re

from arena.verifier.models import Evidence

MIN_QUOTE_CHARS = 20  # shorter "quotes" ("Germany shut down") prove too little


def squash(text: str) -> str:
    """Lowercase, single spaces, no outer quote marks or final full stop: for
    matching quotes."""
    return (
        re.sub(r"\s+", " ", text)
        .strip()
        .strip("\"'\u201c\u201d\u2018\u2019")
        .rstrip(".")
        .strip()
        .lower()
    )


def cite(quotes: list[str], evidence: list[Evidence]) -> tuple[list[str], list[str]]:
    """The quotes that really appear in the evidence (a passage, or a sentence of a
    fetched page), and the URL each one came from. The URLs are taken from the
    evidence, never from the model, so a verdict can't pair a real quote with the
    wrong source. A quote may be part of a passage; case, spacing and outer quote
    marks don't matter."""
    kept, urls = [], []
    for quote in quotes:
        q = squash(quote)
        source = next(
            (e for e in evidence if len(q) >= MIN_QUOTE_CHARS and q in squash(e.quote)),
            None,
        )
        if source is not None:
            kept.append(quote)
            if source.url not in urls:
                urls.append(source.url)
    return kept, urls
