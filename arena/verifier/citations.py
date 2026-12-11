
from __future__ import annotations

import re

from arena.core.schemas import Evidence


def squash(text: str) -> str:
    """Lowercase, single spaces, no outer quote marks or final full stop: for matching quotes."""
    return re.sub(r"\s+", " ", text).strip().strip("\"'“”‘’").rstrip(".").strip().lower()


def found_citations(quotes: list[str], urls: list[str],
                    evidence: list[Evidence]) -> tuple[list[str], list[str]]:
    """The quotes and URLs that really appear in the evidence the tools returned. A quote may be
    part of a passage (10 characters at least); case, spacing and outer quote marks don't
    matter. A URL must match exactly, apart from a trailing slash."""
    passages = [squash(e.quote) for e in evidence]
    found_urls = {e.url.rstrip("/") for e in evidence}
    kept_quotes = [q for q in quotes
                   if len(squash(q)) >= 10 and any(squash(q) in p for p in passages)]
    kept_urls = [u for u in urls if u.rstrip("/") in found_urls]
    return kept_quotes, kept_urls
