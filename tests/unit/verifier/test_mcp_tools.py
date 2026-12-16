import json
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.rag.models import Corpus, Method, SearchRequest, SearchResult
from arena.rag.models import Evidence as Passage
from arena.verifier.agent import ClaimAgent
from arena.verifier.fakes import similarity
from arena.verifier.llm import MockBackend
from arena.verifier.mcp_tools import evidence, fact_check, open_mcp_tools
from arena.verifier.models import Claim, ClaimKind, VerdictLabel
from arena.verifier.tools import ToolBudget

SHUTDOWN = (
    "Germany shut down its last three nuclear reactors, Isar 2, Emsland and "
    "Neckarwestheim 2, on 15 April 2023."
)
URL = "https://example.org/germany-nuclear-exit"


def passage(text: str = SHUTDOWN, url: str = URL, **extra) -> Passage:
    """A passage as P2's retrieval returns it."""
    return Passage(
        point_id="p1",
        document_id="d1",
        chunk_index=0,
        text=text,
        start=0,
        end=len(text),
        url=url,
        title="Germany's nuclear exit",
        published_at=datetime(2023, 4, 16, 9, 0, tzinfo=UTC),
        score=0.93,
        **extra,
    )


RATED = passage(
    "Germany closed its final reactors in April 2023.",
    url="https://factcheck.example.org/germany",
    claim="Germany shut down its last three nuclear reactors in April 2023.",
    verdict="True",
)
UNRATED = passage("A page about reactors.", url="https://example.org/other")
SHUTDOWN_PASSAGE = passage()


def app_context(answer) -> MagicMock:
    """An AppContext whose P2 retrieval answers from `answer(request)`, as main's
    server tests mock it."""
    context = MagicMock()
    context.rag_retrieval.search = AsyncMock(side_effect=answer)
    context.build_audit_log_service.return_value.record = AsyncMock()
    return context


def by_corpus(evidence=(SHUTDOWN_PASSAGE,), factchecks=(RATED, UNRATED)):
    def answer(request: SearchRequest) -> SearchResult:
        found = factchecks if request.corpus is Corpus.FACTCHECKS else evidence
        return SearchResult(method=request.method, evidence=list(found))

    return answer


def claim(text: str = "Germany shut down its last three nuclear reactors in 2023."):
    return Claim(
        claim_id="t1-c1", turn_id="t1", text=text, kind=ClaimKind.FACTUAL, priority=1
    )


def test_a_passage_becomes_evidence_the_agent_can_quote():
    ev = evidence(passage())
    assert (ev.quote, ev.url, ev.title) == (SHUTDOWN, URL, "Germany's nuclear exit")
    assert ev.published == date(2023, 4, 16) and ev.source == "local"


def test_a_fact_check_is_scored_by_the_verifiers_own_similarity():
    text = "Germany shut down its last three nuclear reactors in April 2023."
    check = fact_check(RATED, text)
    assert check is not None and check.rating == "True"
    assert check.publisher == "factcheck.example.org"
    # not P2's reranker score (0.93), but the scale the reuse rule was set on
    assert check.score == round(similarity(text, RATED.claim or ""), 2) == 1.0
    assert fact_check(UNRATED, text) is None  # no rating, nothing to reuse


@pytest.mark.asyncio
async def test_the_tool_box_offers_what_the_server_has():
    async with open_mcp_tools(app_context(by_corpus())) as tools:
        assert set(tools.tools) == {"retrieve_evidence", "factcheck_lookup"}
        description = tools.describe()
    assert "check_health" not in description  # the server's own tool isn't wrapped


@pytest.mark.asyncio
async def test_retrieve_evidence_asks_p2_with_the_method_and_limit():
    context = app_context(by_corpus())
    async with open_mcp_tools(context, Method.HYDE) as tools:
        budget = ToolBudget()
        result = await tools.call(
            "retrieve_evidence", {"query": "Germany reactors 2023", "k": 2}, budget
        )
    [request] = [c.args[0] for c in context.rag_retrieval.search.await_args_list]
    assert request.query == "Germany reactors 2023"
    assert request.method is Method.HYDE and request.limit == 2
    assert result.ok and [e.quote for e in result.evidence] == [SHUTDOWN]
    assert f'"{SHUTDOWN}"' in result.text and URL in result.text
    assert budget.used == 1


@pytest.mark.asyncio
async def test_factcheck_lookup_keeps_rated_checks_best_first():
    text = "Germany shut down its last three nuclear reactors in April 2023."
    context = app_context(by_corpus())
    async with open_mcp_tools(context) as tools:
        result = await tools.call(
            "factcheck_lookup", {"claim": text, "k": 1}, ToolBudget()
        )
    [request] = [c.args[0] for c in context.rag_retrieval.search.await_args_list]
    assert request.corpus is Corpus.FACTCHECKS and request.limit == 3
    assert [c.url for c in result.data] == [RATED.url]


@pytest.mark.asyncio
async def test_a_server_error_reaches_the_agent_as_a_failed_call():
    def down(request):
        raise AppException(AppErrorCode.VECTOR_STORE_UNAVAILABLE)

    budget = ToolBudget()
    async with open_mcp_tools(app_context(down)) as tools:
        result = await tools.call("retrieve_evidence", {"query": "Germany"}, budget)
    assert not result.ok and "VECTOR_STORE_UNAVAILABLE" in result.text
    assert not budget.calls[0].ok  # and it still counts against the budget


def step(**fields) -> str:
    return json.dumps(fields)


@pytest.mark.asyncio
async def test_the_agent_checks_a_claim_on_p2s_evidence():
    backend = MockBackend(
        [
            step(
                action="tool",
                tool="retrieve_evidence",
                args={"query": "Germany last nuclear reactors 2023"},
            ),
            step(
                action="verdict",
                label="supported",
                quotes=[SHUTDOWN],
                urls=[],
                rationale="The passage says so.",
            ),
        ]
    )
    async with open_mcp_tools(app_context(by_corpus(factchecks=()))) as tools:
        run = await ClaimAgent(backend, tools, samples=1, decompose=False).check(
            claim()
        )
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert run.verdict.urls == [URL]  # from the quote, as the citation rule says
    assert [c.tool for c in run.calls] == ["factcheck_lookup", "retrieve_evidence"]
    # without P3's tools there is no ledger and no web: the model isn't offered them
    prompt = backend.calls[0][0]["content"]
    assert "web_search" not in prompt and "ledger_lookup" not in prompt


@pytest.mark.asyncio
async def test_a_matching_fact_check_is_reused_without_a_search():
    text = "Germany shut down its last three nuclear reactors in April 2023."
    async with open_mcp_tools(app_context(by_corpus())) as tools:
        run = await ClaimAgent(MockBackend([]), tools).check(claim(text))
    assert run.route == "factcheck" and run.verdict.label is VerdictLabel.SUPPORTED
    assert run.verdict.urls == [RATED.url]


@pytest.mark.asyncio
async def test_a_search_that_keeps_failing_is_not_retried_for_the_whole_budget():
    def down(request):
        raise AppException(AppErrorCode.VECTOR_STORE_UNAVAILABLE)

    queries = ["Germany reactors 2023", "German nuclear exit", "Isar 2 Emsland closure"]
    answers = [
        step(action="tool", tool="retrieve_evidence", args={"query": q})
        for q in queries
    ] + [
        step(
            action="verdict",
            label="unverifiable",
            quotes=[],
            urls=[],
            rationale="The evidence collection is down.",
        )
    ]
    backend = MockBackend(answers)
    async with open_mcp_tools(app_context(down)) as tools:
        run = await ClaimAgent(backend, tools, samples=1, decompose=False).check(
            claim()
        )
    searches = [c for c in run.calls if c.tool == "retrieve_evidence"]
    assert [c.ok for c in searches] == [False, False, False]
    assert "probably down" in (searches[2].error or "")  # refused, never sent
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE
    assert len(run.calls) < 8  # the budget wasn't spent on a dead server
