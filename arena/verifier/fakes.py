

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from arena.core.schemas import Evidence
from arena.verifier.tools import Tool, ToolBox

# Test passages over example.org (a domain reserved for examples). They are short summaries
# written for testing, not quotes from real sources.
LOCAL = [
    Evidence(quote="Nuclear power produced about 65% of France's electricity in 2023.",
             url="https://example.org/evidence/france-electricity-2023",
             title="France electricity report 2023", published=date(2024, 2, 1),
             source="local"),
    Evidence(quote="Germany shut down its last three nuclear reactors on 15 April 2023.",
             url="https://example.org/evidence/germany-nuclear-exit",
             title="Germany completes nuclear exit", published=date(2023, 4, 16),
             source="local"),
    Evidence(quote="The cost of electricity from solar panels fell by about 85% between 2010 "
                   "and 2020.",
             url="https://example.org/evidence/solar-costs", title="Renewable costs 2020",
             published=date(2021, 6, 1), source="local"),
    Evidence(quote="Construction of the Flamanville 3 reactor began in 2007; it was first "
                   "connected to the grid in December 2024.",
             url="https://example.org/evidence/flamanville-3", title="Flamanville 3 timeline",
             published=date(2024, 12, 21), source="local"),
]
WEB = [
    Evidence(quote="Germany's power-sector emissions fell in 2023 to their lowest level in "
                   "decades, as coal use dropped.",
             url="https://example.org/evidence/germany-emissions-2023",
             title="Germany power emissions 2023", published=date(2024, 1, 4),
             source="web"),
]


class SearchArgs(BaseModel):
    """Arguments of both fake search tools. Unknown arguments are an error."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3)
    k: int = Field(default=3, ge=1, le=10)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def search(docs: list[Evidence], query: str, k: int) -> list[Evidence]:
    """The passages sharing at least 2 longer words with the query, best match first."""
    wanted = _words(query)
    scored = [(len(wanted & _words(f"{d.quote} {d.title or ''}")), d) for d in docs]
    hits = sorted([(s, d) for s, d in scored if s >= 2], key=lambda sd: -sd[0])  # ties: corpus order
    return [d.model_copy(update={"score": float(s)}) for s, d in hits[:k]]


def fake_toolbox(local: list[Evidence] = LOCAL, web: list[Evidence] = WEB) -> ToolBox:
    """The verifier's tools, faked: local evidence first, the web when that isn't enough."""
    return ToolBox([
        Tool("retrieve_evidence",
             "Search the local evidence collection. Cheap: try it first.",
             SearchArgs, lambda query, k: search(local, query, k)),
        Tool("web_search",
             "Search the web. Slower: use it when the local evidence is not enough.",
             SearchArgs, lambda query, k: search(web, query, k)),
    ])
