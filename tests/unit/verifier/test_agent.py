import json

import pytest
from pydantic import ValidationError

from arena.verifier import ClaimAgent
from arena.verifier.agent import BUDGET_USED_UP, MAX_REJECTIONS, AgentStep
from arena.verifier.fakes import FACTCHECKS, SearchArgs, fake_toolbox
from arena.verifier.llm import FaultyBackend, MockBackend
from arena.verifier.models import Claim, ClaimKind, FactCheck, VerdictLabel
from arena.verifier.tools import Tool

SHUTDOWN = "Germany shut down its last three nuclear reactors on 15 April 2023."
SHUTDOWN_URL = "https://example.org/evidence/germany-nuclear-exit"
EMISSIONS = (
    "Germany's power-sector emissions fell in 2023 to their lowest level in decades, "
    "as coal use dropped."
)
EMISSIONS_URL = "https://example.org/evidence/germany-emissions-2023"
EMISSIONS_CLAIM = "Germany's power-sector emissions rose in 2023."
CHECKED_CLAIM = (
    "Germany's carbon emissions rose after it shut its nuclear plants."  # 0.89 match
)


def claim(
    text: str = "Germany shut down its last three nuclear reactors in April 2023.",
    kind: ClaimKind = ClaimKind.FACTUAL,
    source: str | None = None,
) -> Claim:
    return Claim(
        claim_id="t1-c1",
        turn_id="t1",
        text=text,
        kind=kind,
        priority=1,
        named_source=source,
    )


def tool(name: str = "retrieve_evidence", **args) -> str:
    args = args or {"query": "Germany reactors"}
    return json.dumps({"action": "tool", "tool": name, "args": args})


def verdict(label: str = "supported", quotes=(SHUTDOWN,), urls=(SHUTDOWN_URL,)) -> str:
    return json.dumps(
        {
            "action": "verdict",
            "label": label,
            "quotes": list(quotes),
            "urls": list(urls),
            "rationale": "The evidence says so.",
        }
    )


def agent(
    answers, tools=None, reuse: bool = False, **kw
) -> tuple[ClaimAgent, MockBackend]:
    """An agent on scripted answers. The ledger and fact-check reuse is off unless
    asked for, so each test sees only the part it is about."""
    backend = MockBackend(list(answers))
    kw.setdefault("use_ledger", reuse)
    kw.setdefault("use_factchecks", reuse)
    kw.setdefault("samples", 1)  # commit 5's parts have their own tests
    kw.setdefault("decompose", False)
    kw.setdefault("check_sources", False)
    return ClaimAgent(backend, tools or fake_toolbox(), **kw), backend


WEB_ROUTE = [
    tool(query="Germany power emissions 2023"),
    tool("web_search", query="Germany power emissions 2023"),
    tool("fetch_page", url=EMISSIONS_URL),
]


@pytest.mark.asyncio
async def test_one_search_then_a_verdict():
    ag, backend = agent(
        [tool(query="Germany last nuclear reactors shut down"), verdict()]
    )
    run = await ag.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED and run.route == "search"
    assert run.verdict.quotes == [SHUTDOWN] and run.verdict.urls == [SHUTDOWN_URL]
    assert run.verdict.claim_id == "t1-c1"
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]
    assert [e.url for e in run.evidence] == [SHUTDOWN_URL]
    assert [m["role"] for m in run.messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert len(backend.calls) == 2


@pytest.mark.asyncio
async def test_the_model_reads_the_tool_result_and_the_calls_left():
    ag, backend = agent(
        [tool(query="Germany last nuclear reactors shut down"), verdict()]
    )
    await ag.check(claim())
    result = backend.calls[1][-1]["content"]
    assert result.startswith("Result of retrieve_evidence:\n[1] ")
    assert SHUTDOWN in result and "Tool calls left: 7." in result


@pytest.mark.asyncio
async def test_a_bad_tool_call_is_shown_to_the_model_and_costs_a_call():
    ag, backend = agent([tool("check_facts", claim="x"), tool(), verdict()])
    run = await ag.check(claim())
    assert [c.ok for c in run.calls] == [False, True]
    assert "Error: unknown tool 'check_facts'" in backend.calls[1][-1]["content"]
    assert "Tool calls left: 7." in backend.calls[1][-1]["content"]


@pytest.mark.asyncio
async def test_invalid_json_is_retried_without_spending_budget():
    ag, backend = agent(["I think I should search first.", tool(), verdict()])
    run = await ag.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert len(run.calls) == 1 and len(backend.calls) == 3


@pytest.mark.asyncio
async def test_when_the_budget_is_used_up_the_model_is_told_to_give_its_verdict():
    ag, backend = agent(
        [
            tool(),
            tool(query="Germany nuclear exit"),
            verdict("unverifiable", quotes=[], urls=[]),
        ],
        max_calls=2,
    )
    run = await ag.check(claim())
    assert len(run.calls) == 2
    assert backend.calls[2][-1]["content"].startswith(BUDGET_USED_UP)
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 1.0
    )


@pytest.mark.asyncio
async def test_a_model_that_keeps_calling_tools_is_stopped():
    ag, _ = agent(
        [tool(), tool(query="Germany nuclear exit"), tool(query="Germany 2023")],
        max_calls=2,
    )
    run = await ag.check(claim())
    assert len(run.calls) == 2
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    )
    assert "budget of 2 tool calls" in run.verdict.rationale


@pytest.mark.asyncio
@pytest.mark.parametrize("max_calls", [4, 8, 12])  # experiment E5's budgets
async def test_the_whole_budget_can_be_used(max_calls):
    searches = [tool(query=f"Germany reactors {n}") for n in range(max_calls)]
    ag, _ = agent([*searches, verdict()], max_calls=max_calls)
    run = await ag.check(claim())
    assert len(run.calls) == max_calls and all(c.ok for c in run.calls)
    assert run.verdict.label is VerdictLabel.SUPPORTED


@pytest.mark.asyncio
async def test_a_per_tool_limit_holds_inside_the_agent():
    ag, _ = agent(
        [tool(), tool(query="Germany nuclear exit"), verdict()],
        per_tool={"retrieve_evidence": 1},
    )
    run = await ag.check(claim())
    assert [c.ok for c in run.calls] == [True, False]


@pytest.mark.asyncio
async def test_each_claim_gets_a_fresh_budget():
    ag, _ = agent(
        [tool(), tool(query="Germany nuclear exit"), verdict(), tool(), verdict()],
        max_calls=2,
    )
    first, second = await ag.check(claim()), await ag.check(claim())
    assert len(first.calls) == 2 and len(second.calls) == 1


@pytest.mark.asyncio
async def test_a_prediction_is_unverifiable_without_any_call():
    ag, backend = agent([], reuse=True)
    run = await ag.check(
        claim("By 2040 nuclear will be the cheapest source.", ClaimKind.PREDICTION)
    )
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.route == "prediction"
    assert run.calls == [] and backend.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", FaultyBackend.MODES)
async def test_a_broken_model_gives_unverifiable_not_a_crash(mode):
    run = await ClaimAgent(
        FaultyBackend(mode),
        fake_toolbox(),
        samples=1,
        use_ledger=False,
        use_factchecks=False,
    ).check(claim())
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    )
    assert "no valid answer" in run.verdict.rationale and run.calls == []


def test_the_system_prompt_lists_the_search_tools_and_the_budget():
    ag, _ = agent([], max_calls=5)
    assert "- retrieve_evidence(query: string, k: integer)" in ag.system_prompt
    assert "- web_search(query: string, k: integer)" in ag.system_prompt
    assert "- fetch_page(url: string)" in ag.system_prompt
    assert (
        "ledger_lookup(" not in ag.system_prompt
        and "factcheck_lookup(" not in ag.system_prompt
    )
    assert "- ingest(" not in ag.system_prompt  # no write token
    assert "at most 5 tool calls" in ag.system_prompt and "$" not in ag.system_prompt


@pytest.mark.asyncio
async def test_the_named_source_is_passed_on():
    ag, backend = agent([tool(), verdict()])
    await ag.check(
        claim("A 2023 MIT study shows reactors are safe.", source="a 2023 MIT study")
    )
    assert "The speaker cites: a 2023 MIT study" in backend.calls[0][1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("think, switch", [(False, "/no_think"), (True, "/think")])
async def test_the_thinking_toggle_ends_every_user_message(think, switch):
    ag, backend = agent([tool(), verdict()], think=think)
    run = await ag.check(claim())
    users = [m["content"] for m in run.messages if m["role"] == "user"]
    assert len(users) == 2 and all(u.endswith("\n" + switch) for u in users)
    assert [o["think"] for o in backend.options] == [
        think,
        think,
    ]  # and through the API


@pytest.mark.parametrize(
    "step, problem",
    [
        ({"action": "tool"}, 'a "tool" step needs "tool"'),
        ({"action": "verdict", "rationale": "x"}, 'a "verdict" step needs "label"'),
        ({"action": "verdict", "label": "true", "rationale": "x"}, "label"),
        ({"action": "search", "tool": "web_search"}, "action"),
        (
            {"action": "tool", "tool": "web_search", "reason": "x"},
            "Extra inputs are not permitted",
        ),
    ],
)
def test_agent_step_rejects_bad_answers(step, problem):
    with pytest.raises(ValidationError, match=problem):
        AgentStep.model_validate(step)


@pytest.mark.asyncio
async def test_a_verdict_before_any_search_is_sent_back():
    ag, backend = agent([verdict(), tool(), verdict()])
    run = await ag.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED and len(run.calls) == 1
    assert backend.calls[1][-1]["content"].startswith(
        "Verdict rejected: call a tool to search for evidence before giving a verdict."
    )


@pytest.mark.asyncio
async def test_an_invented_quote_is_sent_back():
    invented = verdict(
        quotes=["Germany's last reactors closed in December 2023."],
        urls=["https://example-source.com/germany"],
    )
    ag, backend = agent([tool(), invented, verdict()])
    run = await ag.check(claim())
    assert run.verdict.quotes == [SHUTDOWN] and run.verdict.urls == [SHUTDOWN_URL]
    note = backend.calls[2][-1]["content"]
    assert note.startswith(
        "Verdict rejected: a verdict other than unverifiable must quote"
    )


@pytest.mark.asyncio
async def test_the_urls_come_from_the_quotes_not_from_the_model():
    ag, backend = agent([tool(), verdict(urls=["https://made-up.org/x"])])
    run = await ag.check(claim())
    assert run.verdict.urls == [SHUTDOWN_URL] and len(backend.calls) == 2


@pytest.mark.asyncio
async def test_part_of_a_passage_counts_as_a_quote():
    part = '"germany shut down its last three nuclear reactors"'
    ag, _ = agent([tool(), verdict(quotes=[part])])
    assert (await ag.check(claim())).verdict.quotes == [part]


@pytest.mark.asyncio
async def test_a_fragment_too_short_to_prove_anything_is_not_a_quote():
    ag, backend = agent([tool(), verdict(quotes=["Germany shut down"]), verdict()])
    run = await ag.check(claim())
    assert run.verdict.quotes == [SHUTDOWN] and len(backend.calls) == 3


@pytest.mark.asyncio
async def test_after_too_many_rejections_the_claim_is_unverifiable():
    invented = verdict(quotes=["Something no tool ever returned, invented."], urls=[])
    ag, backend = agent([tool()] + [invented] * (MAX_REJECTIONS + 1))
    run = await ag.check(claim())
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    )
    assert "cited nothing the tools had returned" in run.verdict.rationale
    assert len(backend.calls) == 1 + MAX_REJECTIONS + 1


@pytest.mark.asyncio
async def test_unverifiable_needs_no_quote_after_a_search():
    ag, _ = agent(
        [tool(query="price of bananas in Peru"), verdict("unverifiable", [], [])]
    )
    run = await ag.check(claim("Bananas cost twice as much in Peru as in 2010."))
    assert (
        run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 1.0
    )


@pytest.mark.asyncio
async def test_the_web_route_search_then_fetch_then_cite_the_page():
    ag, backend = agent(
        [*WEB_ROUTE, verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL])]
    )
    run = await ag.check(claim(EMISSIONS_CLAIM))
    assert [c.tool for c in run.calls] == [
        "retrieve_evidence",
        "web_search",
        "fetch_page",
    ]
    assert all(c.ok for c in run.calls)
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR
    assert run.verdict.quotes == [EMISSIONS] and run.verdict.urls == [EMISSIONS_URL]
    assert backend.calls[3][-1]["content"].startswith(
        f"Result of fetch_page:\nPage: (Germany power emissions 2023, 2024-01-04) "
        f"{EMISSIONS_URL}"
    )


@pytest.mark.asyncio
async def test_the_web_comes_after_the_local_evidence():
    ag, backend = agent(
        [
            tool("web_search", query="Germany power emissions 2023"),
            *WEB_ROUTE,
            verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL]),
        ]
    )
    run = await ag.check(claim(EMISSIONS_CLAIM))
    assert (run.calls[0].tool, run.calls[0].ok) == ("web_search", False)
    assert backend.calls[1][-1]["content"].startswith(
        "Refused: search the local evidence (retrieve_evidence) before the web."
    )
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR


@pytest.mark.asyncio
async def test_only_a_page_from_the_search_results_can_be_fetched():
    wind = "https://example.org/evidence/wind-permits"
    ag, backend = agent([tool(), tool("fetch_page", url=wind), verdict()])
    run = await ag.check(claim())
    assert run.calls[1].ok is False
    assert (
        "fetch only a URL from your web_search results"
        in backend.calls[2][-1]["content"]
    )


@pytest.mark.asyncio
async def test_a_search_snippet_cannot_be_quoted():
    snippet_only = [
        *WEB_ROUTE[:2],
        verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL]),
        WEB_ROUTE[2],
        verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL]),
    ]
    ag, backend = agent(snippet_only)
    run = await ag.check(claim(EMISSIONS_CLAIM))
    assert "search snippets can't be quoted" in backend.calls[3][-1]["content"]
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR  # after it fetched the page


@pytest.mark.asyncio
async def test_a_repeated_search_must_be_rewritten():
    ag, backend = agent(
        [
            tool(query="Germany carbon output"),
            tool(query="germany CARBON output."),
            tool(query="Germany power emissions 2023"),
            WEB_ROUTE[1],
            WEB_ROUTE[2],
            verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL]),
        ]
    )
    run = await ag.check(claim(EMISSIONS_CLAIM))
    assert [c.ok for c in run.calls][:3] == [True, False, True]
    assert "rewrite the query" in backend.calls[2][-1]["content"]
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR


@pytest.mark.asyncio
async def test_the_ledger_and_fact_check_tools_are_not_for_the_loop():
    ag, backend = agent([tool("ledger_lookup", claim="x y z"), tool(), verdict()])
    run = await ag.check(claim())
    assert run.calls[0].ok is False
    assert "already looked up" in backend.calls[1][-1]["content"]


@pytest.mark.asyncio
async def test_a_cited_web_page_is_ingested_and_then_found_locally():
    tools = fake_toolbox(ingest_token="token")
    ag, _ = agent(
        [
            *WEB_ROUTE,
            verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL]),
            tool(query="Germany power emissions 2023"),
            verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL]),
        ],
        tools=tools,
    )
    first = await ag.check(claim(EMISSIONS_CLAIM))
    assert [c.tool for c in first.calls] == [
        "retrieve_evidence",
        "web_search",
        "fetch_page",
        "ingest",
    ]  # after the verdict
    assert ag.ingested == {EMISSIONS_URL}
    second = await ag.check(claim("Germany's power-sector emissions fell in 2023."))
    assert [c.tool for c in second.calls] == ["retrieve_evidence"]  # found locally now
    assert second.verdict.urls == [EMISSIONS_URL]


@pytest.mark.asyncio
async def test_a_page_read_but_not_cited_is_not_ingested():
    ag, _ = agent(
        [*WEB_ROUTE, verdict("unverifiable", [], [])],
        tools=fake_toolbox(ingest_token="token"),
    )
    run = await ag.check(claim(EMISSIONS_CLAIM))
    assert "ingest" not in [c.tool for c in run.calls] and ag.ingested == set()


@pytest.mark.asyncio
async def test_without_a_write_token_nothing_is_ingested():
    ag, _ = agent([*WEB_ROUTE, verdict("refuted_major", [EMISSIONS], [EMISSIONS_URL])])
    run = await ag.check(claim(EMISSIONS_CLAIM))
    assert "ingest" not in [c.tool for c in run.calls]


@pytest.mark.asyncio
async def test_the_model_cannot_ingest_by_itself():
    ag, backend = agent(
        [tool(), tool("ingest", url=EMISSIONS_URL), verdict()],
        tools=fake_toolbox(ingest_token="token"),
    )
    assert "ingest(" not in ag.system_prompt
    run = await ag.check(claim())
    assert run.calls[1].ok is False
    assert (
        "ingested automatically after your verdict" in backend.calls[2][-1]["content"]
    )


@pytest.mark.asyncio
async def test_web_searches_are_limited_to_three_per_claim():
    searches = [
        tool("web_search", query=f"Germany power emissions {n}") for n in range(4)
    ]
    ag, _ = agent([tool(), *searches, verdict()])
    run = await ag.check(claim())
    assert [c.ok for c in run.calls if c.tool == "web_search"] == [
        True,
        True,
        True,
        False,
    ]
    assert "limit of 3 calls" in (run.calls[-1].error or "")


def test_the_web_search_limit_can_be_changed():
    ag, _ = agent([], per_tool={"web_search": 5})
    assert ag.per_tool == {"web_search": 5}


@pytest.mark.asyncio
async def test_a_claim_in_the_ledger_is_reused_without_the_model():
    ag, backend = agent([], reuse=True)
    run = await ag.check(claim("France gets 70% of its electricity from nuclear."))
    assert run.route == "ledger" and backend.calls == []
    assert (
        run.verdict.label is VerdictLabel.REFUTED_MINOR
        and run.verdict.claim_id == "t1-c1"
    )
    assert run.verdict.rationale.startswith(
        "Reused from the ledger (d0-t2-c1, match 0.83)"
    )
    assert [c.tool for c in run.calls] == ["ledger_lookup"]


@pytest.mark.asyncio
async def test_a_professional_fact_check_is_reused_without_the_model():
    ag, backend = agent([], reuse=True)
    run = await ag.check(claim(CHECKED_CLAIM))
    assert run.route == "factcheck" and backend.calls == []
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR
    assert run.verdict.quotes == [FACTCHECKS[0].claim] and run.verdict.urls == [
        FACTCHECKS[0].url
    ]
    assert "Example Fact Check rated the matching claim" in run.verdict.rationale
    assert [c.tool for c in run.calls] == ["ledger_lookup", "factcheck_lookup"]


@pytest.mark.asyncio
async def test_without_a_close_match_the_lookups_are_kept_and_the_search_runs():
    ag, _ = agent([tool(), verdict()], reuse=True)
    run = await ag.check(claim())
    assert run.route == "search"
    assert [c.tool for c in run.calls] == [
        "ledger_lookup",
        "factcheck_lookup",
        "retrieve_evidence",
    ]


# P1: blocked during G1 evaluation, against leaks
@pytest.mark.asyncio
async def test_fact_checks_can_be_switched_off():
    ag, backend = agent(
        [tool(), verdict("unverifiable", [], [])], use_ledger=True, use_factchecks=False
    )
    run = await ag.check(claim(CHECKED_CLAIM))
    assert run.route == "search" and len(backend.calls) == 2


@pytest.mark.asyncio
async def test_a_weaker_match_than_reuse_at_is_not_reused():
    ag, _ = agent(
        [
            tool(query="France electricity nuclear"),
            verdict(
                "refuted_minor",
                ["Nuclear power produced about 65% of France's electricity in 2023."],
            ),
        ],
        reuse=True,
        reuse_at=0.9,
    )
    run = await ag.check(claim("France gets 70% of its electricity from nuclear."))
    assert run.route == "search"


@pytest.mark.asyncio
async def test_a_rating_we_cant_map_is_not_reused():
    odd = FactCheck(
        claim=FACTCHECKS[0].claim,
        rating="Needs context",
        publisher="X",
        url="https://example.org/factcheck/x",
    )
    ag, _ = agent(
        [tool(), verdict("unverifiable", [], [])],
        tools=fake_toolbox(factchecks=[odd]),
        reuse=True,
    )
    run = await ag.check(claim(CHECKED_CLAIM))
    assert run.route == "search"


@pytest.mark.asyncio
async def test_when_local_search_fails_the_web_is_allowed():
    def broken(query: str, k: int):
        raise ConnectionError("the evidence collection is down")

    tools = fake_toolbox()
    tools.tools["retrieve_evidence"] = Tool(
        "retrieve_evidence", "Search the local evidence.", SearchArgs, broken
    )
    answers = [
        tool("retrieve_evidence", query="Germany power emissions 2023"),
        tool("web_search", query="Germany power emissions 2023"),
        verdict("unverifiable", []),
    ]
    run = await ClaimAgent(MockBackend(answers), tools, samples=1).check(claim())
    web = [c for c in run.calls if c.tool == "web_search"]
    assert web and web[0].ok  # not refused as "search the local evidence first"
