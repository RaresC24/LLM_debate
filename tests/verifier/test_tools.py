import pytest
from pydantic import BaseModel, ConfigDict

from arena.verifier.fakes import LOCAL, fake_toolbox, search
from arena.verifier.tools import MAX_TOOL_CALLS, Tool, ToolBox, ToolBudget, render


class EchoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str


def recording_box():
    """A one-tool box that records every time the tool really runs."""
    ran = []
    box = ToolBox([Tool("echo", "Repeat the text.", EchoArgs, lambda text: ran.append(text) or text)])
    return box, ran



def test_a_valid_call_runs_and_is_recorded():
    box, ran = recording_box()
    budget = ToolBudget()
    result = box.call("echo", {"text": "hi"}, budget)
    assert result.ok and result.text == "hi" and ran == ["hi"]
    assert [(c.tool, c.args, c.ok) for c in budget.calls] == [("echo", {"text": "hi"}, True)]


@pytest.mark.parametrize("args, problem", [
    ({}, "text: Field required"),
    ({"text": "hi", "loud": True}, "loud: Extra inputs are not permitted"),
    ({"text": 42}, "text: Input should be a valid string"),
])
def test_invalid_arguments_never_reach_the_tool(args, problem):
    box, ran = recording_box()
    budget = ToolBudget()
    result = box.call("echo", args, budget)
    assert not result.ok and problem in result.text
    assert ran == []                           # the tool never ran
    assert budget.used == 1                    # but the attempt counts


def test_an_unknown_tool_is_an_error_that_counts():
    box, _ = recording_box()
    budget = ToolBudget()
    result = box.call("delete_everything", {}, budget)
    assert not result.ok and "unknown tool 'delete_everything'" in result.text
    assert "echo" in result.text and budget.used == 1


def test_a_tool_that_crashes_does_not_crash_the_agent():
    def broken(text):
        raise RuntimeError("server down")
    box = ToolBox([Tool("echo", "Repeat the text.", EchoArgs, broken)])
    budget = ToolBudget()
    result = box.call("echo", {"text": "hi"}, budget)
    assert not result.ok and "echo failed: server down" in result.text
    assert budget.calls[0].ok is False


def test_two_tools_with_the_same_name_are_refused():
    tool = Tool("echo", "Repeat the text.", EchoArgs, lambda text: text)
    with pytest.raises(ValueError):
        ToolBox([tool, tool])



def test_the_default_budget_is_8_calls_per_claim():
    assert ToolBudget().max_calls == MAX_TOOL_CALLS == 8


@pytest.mark.parametrize("max_calls", [4, 8, 12])  # the budgets experiment E5 compares
def test_no_call_runs_once_the_budget_is_used_up(max_calls):
    box, ran = recording_box()
    budget = ToolBudget(max_calls=max_calls)
    for i in range(max_calls):
        assert box.call("echo", {"text": str(i)}, budget).ok
    assert budget.left == 0
    result = box.call("echo", {"text": "one more"}, budget)
    assert not result.ok and "budget is used up" in result.text
    assert len(ran) == max_calls and budget.used == max_calls  # refused, not run, not counted


def test_a_per_tool_limit_refuses_but_still_counts():
    box, ran = recording_box()
    budget = ToolBudget(max_calls=8, per_tool={"echo": 2})
    results = [box.call("echo", {"text": str(i)}, budget) for i in range(3)]
    assert [r.ok for r in results] == [True, True, False]
    assert "limit of 2 calls" in results[2].text
    assert ran == ["0", "1"] and budget.used == 3 and budget.left == 5



def test_evidence_is_numbered_with_title_date_and_url():
    result = render(LOCAL[:2])
    assert result.ok and result.evidence == LOCAL[:2]
    assert result.text.splitlines()[0] == (
        '[1] "Nuclear power produced about 65% of France\'s electricity in 2023." '
        "((fake) France electricity report 2023, 2024-02-01) "
        "https://example.org/fake/france-electricity-2023")
    assert result.text.splitlines()[1].startswith("[2] ")


def test_no_results_says_so():
    assert render([]).text == "No results."


def test_describe_lists_each_tool_with_its_arguments():
    lines = fake_toolbox().describe().splitlines()
    assert lines[0].startswith("- retrieve_evidence(query: string, k: integer): Search the local")
    assert lines[1].startswith("- web_search(query: string, k: integer): Search the web")



def test_fake_search_finds_the_best_match_first():
    hits = search(LOCAL, "share of France electricity from nuclear power", k=3)
    assert hits[0].url.endswith("france-electricity-2023")
    assert hits[0].score is not None and hits[0].score >= 2


def test_fake_search_without_a_match_returns_nothing():
    assert search(LOCAL, "price of bananas in Peru", k=3) == []


def test_fake_toolbox_local_and_web():
    box, budget = fake_toolbox(), ToolBudget()
    local = box.call("retrieve_evidence", {"query": "Germany nuclear reactors shut down"}, budget)
    web = box.call("web_search", {"query": "Germany emissions 2023 coal", "k": 1}, budget)
    assert local.ok and local.evidence[0].source == "local"
    assert web.ok and [e.source for e in web.evidence] == ["web"]
    assert box.call("retrieve_evidence", {"query": "hi"}, budget).ok is False  # query too short
    assert budget.used == 3
