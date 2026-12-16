import pytest
from pydantic import BaseModel, ConfigDict

from arena.verifier.fakes import (
    LEDGER,
    LOCAL,
    PAGES,
    fake_toolbox,
    search,
    similarity,
    web_search,
)
from arena.verifier.tools import (
    MAX_PAGE_SENTENCES,
    MAX_TOOL_CALLS,
    Tool,
    ToolBox,
    ToolBudget,
    render,
)

EMISSIONS_URL = "https://example.org/evidence/germany-emissions-2023"


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


def recording_box():
    """A one-tool box that records every time the tool really runs."""
    ran = []
    box = ToolBox(
        [
            Tool(
                "echo",
                "Repeat the text.",
                EchoArgs,
                lambda text: ran.append(text) or text,
            )
        ]
    )
    return box, ran


@pytest.mark.asyncio
async def test_a_valid_call_runs_and_is_recorded():
    box, ran = recording_box()
    budget = ToolBudget()
    result = await box.call("echo", {"text": "hi"}, budget)
    assert result.ok and result.text == "hi" and ran == ["hi"]
    assert [(c.tool, c.args, c.ok) for c in budget.calls] == [
        ("echo", {"text": "hi"}, True)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, problem",
    [
        ({}, "text: Field required"),
        ({"text": "hi", "loud": True}, "loud: Extra inputs are not permitted"),
        ({"text": 42}, "text: Input should be a valid string"),
    ],
)
async def test_invalid_arguments_never_reach_the_tool(args, problem):
    box, ran = recording_box()
    budget = ToolBudget()
    result = await box.call("echo", args, budget)
    assert not result.ok and problem in result.text
    assert ran == []  # the tool never ran
    assert budget.used == 1  # but the attempt counts


@pytest.mark.asyncio
async def test_an_unknown_tool_is_an_error_that_counts():
    box, _ = recording_box()
    budget = ToolBudget()
    result = await box.call("delete_everything", {}, budget)
    assert not result.ok and "unknown tool 'delete_everything'" in result.text
    assert "echo" in result.text and budget.used == 1


@pytest.mark.asyncio
async def test_a_tool_that_crashes_does_not_crash_the_agent():
    def broken(text):
        raise RuntimeError("server down")

    box = ToolBox([Tool("echo", "Repeat the text.", EchoArgs, broken)])
    budget = ToolBudget()
    result = await box.call("echo", {"text": "hi"}, budget)
    assert not result.ok and "echo failed: server down" in result.text
    assert budget.calls[0].ok is False


def test_two_tools_with_the_same_name_are_refused():
    tool = Tool("echo", "Repeat the text.", EchoArgs, lambda text: text)
    with pytest.raises(ValueError):
        ToolBox([tool, tool])


def test_the_default_budget_is_8_calls_per_claim():
    assert ToolBudget().max_calls == MAX_TOOL_CALLS == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("max_calls", [4, 8, 12])  # the budgets experiment E5 compares
async def test_no_call_runs_once_the_budget_is_used_up(max_calls):
    box, ran = recording_box()
    budget = ToolBudget(max_calls=max_calls)
    for i in range(max_calls):
        assert (await box.call("echo", {"text": str(i)}, budget)).ok
    assert budget.left == 0
    result = await box.call("echo", {"text": "one more"}, budget)
    assert not result.ok and "budget is used up" in result.text
    assert (
        len(ran) == max_calls and budget.used == max_calls
    )  # refused, not run, not counted


@pytest.mark.asyncio
async def test_a_per_tool_limit_refuses_but_still_counts():
    box, ran = recording_box()
    budget = ToolBudget(max_calls=8, per_tool={"echo": 2})
    results = [await box.call("echo", {"text": str(i)}, budget) for i in range(3)]
    assert [r.ok for r in results] == [True, True, False]
    assert "limit of 2 calls" in results[2].text
    assert ran == ["0", "1"] and budget.used == 3 and budget.left == 5


def test_evidence_is_numbered_with_title_date_and_url():
    result = render(LOCAL[:2])
    assert result.ok and result.evidence == LOCAL[:2]
    assert result.text.splitlines()[0] == (
        '[1] "Nuclear power produced about 65% of France\'s electricity in 2023." '
        "(France electricity report 2023, 2024-02-01) "
        "https://example.org/evidence/france-electricity-2023"
    )
    assert result.text.splitlines()[1].startswith("[2] ")


def test_no_results_says_so():
    assert render([]).text == "No results."


def test_describe_lists_each_tool_with_its_arguments():
    lines = (
        fake_toolbox()
        .describe(exclude=("ledger_lookup", "factcheck_lookup"))
        .splitlines()
    )
    assert lines[0].startswith(
        "- retrieve_evidence(query: string, k: integer): Search the local"
    )
    assert lines[1].startswith(
        "- web_search(query: string, k: integer): Search the web"
    )
    assert lines[2].startswith("- fetch_page(url: string): Read a page")
    assert len(lines) == 3  # no ingest without a write token


def test_fake_search_finds_the_best_match_first():
    hits = search(LOCAL, "share of France electricity from nuclear power", k=3)
    assert hits[0].url.endswith("france-electricity-2023")
    assert hits[0].score is not None and hits[0].score >= 2


def test_fake_search_counts_an_acronym_as_a_strong_match():
    passages = [
        LOCAL[0].model_copy(
            update={
                "quote": "The IPCC was set up in 1988.",
                "url": "https://example.org/ipcc",
            }
        )
    ]
    assert [h.url for h in search(passages, "IPCC founding year", k=3)] == [
        "https://example.org/ipcc"
    ]


def test_fake_search_without_a_match_returns_nothing():
    assert search(LOCAL, "price of bananas in Peru", k=3) == []


@pytest.mark.asyncio
async def test_fake_toolbox_local_and_web():
    box, budget = fake_toolbox(), ToolBudget()
    local = await box.call(
        "retrieve_evidence", {"query": "Germany nuclear reactors shut down"}, budget
    )
    web = await box.call(
        "web_search", {"query": "Germany emissions 2023 coal", "k": 1}, budget
    )
    assert local.ok and local.evidence[0].source == "local"
    assert web.ok and web.evidence == []  # search results are only leads
    assert [r.url for r in web.data] == [EMISSIONS_URL]
    assert (
        await box.call("retrieve_evidence", {"query": "hi"}, budget)
    ).ok is False  # query too short
    assert budget.used == 3


# ---- the web: search results are leads, a fetched page is evidence ----


def test_search_results_are_leads_with_a_snippet():
    result = render(web_search(PAGES, "Germany power emissions 2023", k=3))
    assert result.evidence == []
    assert result.text.splitlines()[0] == (
        f"[1] (Germany power emissions 2023, 2024-01-04) {EMISSIONS_URL}"
    )
    assert (
        result.text.splitlines()[1]
        .strip()
        .startswith("Germany's power-sector emissions fell")
    )
    assert result.text.endswith("(Search results are leads: fetch a page to quote it.)")


def test_a_fetched_page_becomes_quotable_sentences():
    result = render(PAGES[0])
    assert [e.quote for e in result.evidence] == [
        (
            "Germany's power-sector emissions fell in 2023 to their lowest level in "
            "decades, as coal use dropped."
        ),
        "Electricity demand also fell, and renewables supplied more than half of the "
        "power used.",
        "Analysts expect a smaller fall in 2024.",
    ]
    assert {e.url for e in result.evidence} == {EMISSIONS_URL}
    assert {e.source for e in result.evidence} == {"web"}
    assert result.text.startswith(
        f"Page: (Germany power emissions 2023, 2024-01-04) {EMISSIONS_URL}"
    )
    assert result.data is PAGES[0]


def test_a_long_page_is_cut_and_says_so():
    long_text = " ".join(f"Sentence number {i}." for i in range(30))
    page = PAGES[0].model_copy(update={"text": long_text})
    result = render(page)
    assert len(result.evidence) == MAX_PAGE_SENTENCES
    assert result.text.endswith("(the page continues: 10 more sentences)")


@pytest.mark.asyncio
async def test_fetching_an_unknown_page_is_an_error():
    result = await fake_toolbox().call(
        "fetch_page", {"url": "https://made-up.org/x"}, ToolBudget()
    )
    assert not result.ok and "no page at https://made-up.org/x" in result.text


@pytest.mark.asyncio
async def test_fetch_page_needs_a_web_address():
    result = await fake_toolbox().call(
        "fetch_page", {"url": "example.org/x"}, ToolBudget()
    )
    assert not result.ok and "url" in result.text


# ---- ingest: a write, so only with a token ----


def test_ingest_is_only_offered_with_a_write_token():
    assert "ingest" not in fake_toolbox().tools
    assert "ingest" in fake_toolbox(ingest_token="token").tools


@pytest.mark.asyncio
async def test_an_ingested_page_is_found_locally_afterwards():
    box, budget = fake_toolbox(ingest_token="token"), ToolBudget(max_calls=10)
    query = {"query": "Germany power emissions 2023 coal"}
    before = await box.call("retrieve_evidence", query, budget)
    assert EMISSIONS_URL not in {e.url for e in before.evidence}
    assert (await box.call("ingest", {"url": EMISSIONS_URL}, budget)).text.startswith(
        "Ingested 3 passages"
    )
    after = await box.call("retrieve_evidence", query, budget)
    assert (
        after.evidence[0].url == EMISSIONS_URL and after.evidence[0].source == "local"
    )


@pytest.mark.asyncio
async def test_ingesting_into_one_toolbox_leaves_the_others_alone():
    box = fake_toolbox(ingest_token="token")
    await box.call("ingest", {"url": EMISSIONS_URL}, ToolBudget())
    assert EMISSIONS_URL not in {e.url for e in LOCAL}
    fresh = await fake_toolbox().call(
        "retrieve_evidence", {"query": "Germany power emissions coal"}, ToolBudget()
    )
    assert EMISSIONS_URL not in {e.url for e in fresh.evidence}


# ---- the ledger and the fact-check archive ----


@pytest.mark.asyncio
async def test_ledger_lookup_finds_the_same_claim_reworded():
    result = await fake_toolbox().call(
        "ledger_lookup",
        {"claim": "France gets 70% of its electricity from nuclear."},
        ToolBudget(),
    )
    assert [(e.claim_id, e.score) for e in result.data] == [("d0-t2-c1", 0.83)]


@pytest.mark.asyncio
async def test_a_different_number_is_a_different_claim():
    assert (
        similarity(
            "France gets 75% of its electricity from nuclear.", LEDGER[0].claim_text
        )
        == 0.0
    )
    result = await fake_toolbox().call(
        "ledger_lookup",
        {"claim": "France gets 75% of its electricity from nuclear."},
        ToolBudget(),
    )
    assert result.data == [] and result.text == "No results."


@pytest.mark.asyncio
async def test_factcheck_lookup_finds_a_matching_fact_check():
    result = await fake_toolbox().call(
        "factcheck_lookup",
        {"claim": "Germany's emissions rose after it shut its nuclear plants."},
        ToolBudget(),
    )
    assert [(f.publisher, f.rating) for f in result.data] == [
        ("Example Fact Check", "False")
    ]
    assert result.data[0].score == 0.78
