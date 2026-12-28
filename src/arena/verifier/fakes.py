from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel, ConfigDict, Field

from arena.verifier.models import (
    Evidence,
    FactCheck,
    LedgerEntry,
    Page,
    SearchResult,
    Verdict,
    VerdictLabel,
)
from arena.verifier.tools import Tool, ToolBox

# Test data over example.org (a domain reserved for examples). The passages and pages
# are short summaries written for testing, not quotes from real sources.
LOCAL = [
    Evidence(
        quote="Nuclear power produced about 65% of France's electricity in 2023.",
        url="https://example.org/evidence/france-electricity-2023",
        title="France electricity report 2023",
        published=date(2024, 2, 1),
        source="local",
    ),
    Evidence(
        quote="Germany shut down its last three nuclear reactors on 15 April 2023.",
        url="https://example.org/evidence/germany-nuclear-exit",
        title="Germany completes nuclear exit",
        published=date(2023, 4, 16),
        source="local",
    ),
    Evidence(
        quote="The cost of electricity from solar panels fell by about 85% between "
        "2010 and 2020.",
        url="https://example.org/evidence/solar-costs",
        title="Renewable costs 2020",
        published=date(2021, 6, 1),
        source="local",
    ),
    Evidence(
        quote="Construction of the Flamanville 3 reactor began in 2007; it was first "
        "connected to the grid in December 2024.",
        url="https://example.org/evidence/flamanville-3",
        title="Flamanville 3 timeline",
        published=date(2024, 12, 21),
        source="local",
    ),
]
PAGES = [
    Page(
        url="https://example.org/evidence/germany-emissions-2023",
        title="Germany power emissions 2023",
        published=date(2024, 1, 4),
        text="Germany's power-sector emissions fell in 2023 to their lowest level in "
        "decades, "
        "as coal use dropped. Electricity demand also fell, and renewables supplied "
        "more than half of the power used. Analysts expect a smaller fall in 2024.",
    ),
    Page(
        url="https://example.org/evidence/wind-permits",
        title="Wind farm permits in Europe",
        published=date(2024, 5, 2),
        text="Permits for new onshore wind farms in Germany took more than four years "
        "on average in 2023. New rules aim to cut the wait to two years.",
    ),
    Page(
        url="https://example.org/evidence/iea-outlook-2023",
        title="IEA World Energy Outlook 2023 summary",
        published=date(2023, 10, 24),
        text="The IEA's World Energy Outlook 2023 found that solar power is now the "
        "cheapest "
        "source of new electricity in many countries. It expects renewables to supply "
        "about half of the world's electricity by 2030.",
    ),
]
LEDGER = [
    LedgerEntry(
        claim_id="d0-t2-c1",
        debate_id="d0",
        claim_text="France gets 70% of its electricity from nuclear power.",
        verdict=Verdict(
            claim_id="d0-t2-c1",
            label=VerdictLabel.REFUTED_MINOR,
            quotes=[LOCAL[0].quote],
            urls=[LOCAL[0].url],
            confidence=1.0,
            rationale="The 2023 share was about 65%, a little below 70%.",
        ),
    ),
]
FACTCHECKS = [
    FactCheck(
        claim="Germany's carbon emissions rose after it shut down its nuclear plants.",
        rating="False",
        publisher="Example Fact Check",
        url="https://example.org/factcheck/germany-emissions-nuclear",
        published=date(2024, 1, 10),
    ),
]


class SearchArgs(BaseModel):
    """Arguments of the search tools. Unknown arguments are an error."""

    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=3)
    k: int = Field(default=3, ge=1, le=10)


class UrlArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    url: str = Field(pattern=r"^https?://")


class LookupArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str = Field(min_length=3)
    k: int = Field(default=1, ge=1, le=5)


# What the agent reads about each tool, the same for the fake tools and the
# MCP server's (mcp_tools.py), so a prompt doesn't change with the tools behind it.
DESCRIPTIONS = {
    "ledger_lookup": "Find a claim already checked in this or an earlier debate.",
    "factcheck_lookup": "Find a professional fact-check of a matching claim.",
    "retrieve_evidence": "Search the local evidence collection. Cheap: try it first.",
    "web_search": "Search the web when the local evidence is not enough. Returns "
    "leads (title, URL, snippet), not quotable evidence.",
    "fetch_page": "Read a page from your web_search results. Its sentences can be "
    "quoted.",
    "ingest": "Add a page you fetched and relied on to the local collection, so "
    "later claims find it locally.",
}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def _acronyms(text: str) -> set[str]:
    """Names like "IEA", "MIT", "WHO": too short for _words, but a search engine
    finds them."""
    return set(re.findall(r"\b[A-Z]{2,}\b", text))


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


def search(docs: list[Evidence], query: str, k: int) -> list[Evidence]:
    """The passages sharing at least 2 longer words with the query, best match first. An
    acronym such as "IPCC" counts as 2, as in web_search."""
    wanted, acronyms = _words(query), _acronyms(query)
    scored = []
    for d in docs:
        text = f"{d.quote} {d.title or ''}"
        scored.append(
            (len(wanted & _words(text)) + 2 * len(acronyms & _acronyms(text)), d)
        )
    hits = sorted(
        [(s, d) for s, d in scored if s >= 2], key=lambda sd: -sd[0]
    )  # ties: corpus order
    return [d.model_copy(update={"score": float(s)}) for s, d in hits[:k]]


def web_search(pages: list[Page], query: str, k: int) -> list[SearchResult]:
    """Search results for the pages sharing at least 2 longer words with the query.
    The snippet is the page's sentence that matches best, as a search engine would
    show it."""
    wanted, acronyms = _words(query), _acronyms(query)
    hits = []
    for page in pages:
        text = f"{page.title or ''} {page.text}"
        score = len(wanted & _words(text)) + 2 * len(
            acronyms & _acronyms(text)
        )  # names count
        if score >= 2:
            sentences = re.split(r"(?<=[.!?])\s+", page.text)
            snippet = max(sentences, key=lambda s: len(wanted & _words(s)))
            hits.append(
                (
                    score,
                    SearchResult(
                        title=page.title or page.url,
                        url=page.url,
                        snippet=snippet,
                        published=page.published,
                    ),
                )
            )
    return [r for _, r in sorted(hits, key=lambda sr: -sr[0])[:k]]


def similarity(a: str, b: str) -> float:
    """How alike two claims are, 0 to 1: shared longer words, and 0 if their numbers
    differ."""
    if _numbers(a) != _numbers(b):
        return 0.0
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(len(wa), len(wb), 1)


def fake_toolbox(
    local: list[Evidence] = LOCAL,
    pages: list[Page] = PAGES,
    ledger: list[LedgerEntry] = LEDGER,
    factchecks: list[FactCheck] = FACTCHECKS,
    ingest_token: str | None = None,
) -> ToolBox:
    """The verifier's tools, faked: the ledger and fact-check lookups, local
    evidence, web search, reading a page, and (only with a write token) ingesting
    a page into the local collection."""
    local = list(local)  # ingest adds to this copy, never to the shared test data
    by_url = {p.url: p for p in pages}

    def fetch_page(url: str) -> Page:
        if url not in by_url:
            raise ValueError(f"no page at {url}")
        return by_url[url]

    def ingest(url: str) -> str:
        # the fake server's write lock (P3: an HMAC token per write)
        if ingest_token is None:
            raise PermissionError("no write token")
        page = fetch_page(url)
        sentences = re.split(r"(?<=[.!?])\s+", page.text)
        local.extend(
            Evidence(
                quote=s,
                url=page.url,
                title=page.title,
                published=page.published,
                source="local",
            )
            for s in sentences
        )
        return (
            f"Ingested {len(sentences)} passages from {url} into the local collection."
        )

    def lookup(items, text_of, claim: str, k: int):
        scored = [(similarity(claim, text_of(x)), x) for x in items]
        hits = sorted([sx for sx in scored if sx[0] >= 0.5], key=lambda sx: -sx[0])[:k]
        return [x.model_copy(update={"score": round(s, 2)}) for s, x in hits]

    tools = [
        Tool(
            "ledger_lookup",
            DESCRIPTIONS["ledger_lookup"],
            LookupArgs,
            lambda claim, k: lookup(ledger, lambda e: e.claim_text, claim, k),
        ),
        Tool(
            "factcheck_lookup",
            DESCRIPTIONS["factcheck_lookup"],
            LookupArgs,
            lambda claim, k: lookup(factchecks, lambda f: f.claim, claim, k),
        ),
        Tool(
            "retrieve_evidence",
            DESCRIPTIONS["retrieve_evidence"],
            SearchArgs,
            lambda query, k: search(local, query, k),
        ),
        Tool(
            "web_search",
            DESCRIPTIONS["web_search"],
            SearchArgs,
            lambda query, k: web_search(pages, query, k),
        ),
        Tool("fetch_page", DESCRIPTIONS["fetch_page"], UrlArgs, fetch_page),
    ]
    if ingest_token is not None:
        tools.append(Tool("ingest", DESCRIPTIONS["ingest"], UrlArgs, ingest))
    return ToolBox(tools)
