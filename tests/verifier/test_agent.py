import json

import pytest
from pydantic import ValidationError

from arena.core.llm import FaultyBackend, MockBackend
from arena.core.schemas import Claim, ClaimKind, VerdictLabel
from arena.verifier import ClaimAgent
from arena.verifier.agent import BUDGET_USED_UP, MAX_REJECTIONS, AgentStep
from arena.verifier.fakes import fake_toolbox

SHUTDOWN = "Germany shut down its last three nuclear reactors on 15 April 2023."
SHUTDOWN_URL = "https://example.org/evidence/germany-nuclear-exit"
EMISSIONS = ("Germany's power-sector emissions fell in 2023 to their lowest level in decades, as "
             "coal use dropped.")
EMISSIONS_URL = "https://example.org/evidence/germany-emissions-2023"


def claim(text: str = "Germany shut down its last three nuclear reactors in April 2023.",
          kind: ClaimKind = ClaimKind.FACTUAL, source: str | None = None) -> Claim:
    return Claim(claim_id="t1-c1", turn_id="t1", text=text, kind=kind, priority=1,
                 named_source=source)


def tool(name: str = "retrieve_evidence", **args) -> str:
    args = args or {"query": "Germany reactors"}
    return json.dumps({"action": "tool", "tool": name, "args": args})


def verdict(label: str = "supported", quotes=(SHUTDOWN,), urls=(SHUTDOWN_URL,)) -> str:
    return json.dumps({"action": "verdict", "label": label, "quotes": list(quotes),
                       "urls": list(urls), "rationale": "The evidence says so."})


def agent(answers, **kw) -> tuple[ClaimAgent, MockBackend]:
    backend = MockBackend(list(answers))
    return ClaimAgent(backend, fake_toolbox(), **kw), backend



def test_one_search_then_a_verdict():
    ag, backend = agent([tool(query="Germany last nuclear reactors shut down"), verdict()])
    run = ag.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert run.verdict.quotes == [SHUTDOWN] and run.verdict.urls == [SHUTDOWN_URL]
    assert run.verdict.claim_id == "t1-c1"
    assert [c.tool for c in run.calls] == ["retrieve_evidence"]
    assert [e.url for e in run.evidence] == [SHUTDOWN_URL]
    assert [m["role"] for m in run.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert len(backend.calls) == 2


def test_the_model_reads_the_tool_result_and_the_calls_left():
    ag, backend = agent([tool(query="Germany last nuclear reactors shut down"), verdict()])
    ag.check(claim())
    result = backend.calls[1][-1]["content"]
    assert result.startswith("Result of retrieve_evidence:\n[1] ")
    assert SHUTDOWN in result and "Tool calls left: 7." in result


def test_local_first_then_the_web():
    emissions = "Germany's power-sector emissions rose in 2023."
    ag, _ = agent([tool(query="Germany power emissions 2023"),
                   tool("web_search", query="Germany power emissions 2023 coal"),
                   verdict("refuted_major", quotes=[EMISSIONS], urls=[EMISSIONS_URL])])
    run = ag.check(claim(emissions))
    assert [c.tool for c in run.calls] == ["retrieve_evidence", "web_search"]
    assert run.verdict.label is VerdictLabel.REFUTED_MAJOR
    sources = [e.source for e in run.evidence]  # everything found, in the order it was found
    assert sources[-1] == "web" and set(sources[:-1]) == {"local"}


def test_a_bad_tool_call_is_shown_to_the_model_and_costs_a_call():
    ag, backend = agent([tool("check_facts", claim="x"), tool(), verdict()])
    run = ag.check(claim())
    assert [c.ok for c in run.calls] == [False, True]
    assert "Error: unknown tool 'check_facts'" in backend.calls[1][-1]["content"]
    assert "Tool calls left: 7." in backend.calls[1][-1]["content"]


def test_invalid_json_is_retried_without_spending_budget():
    ag, backend = agent(["I think I should search first.", tool(), verdict()])
    run = ag.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED
    assert len(run.calls) == 1 and len(backend.calls) == 3




def test_when_the_budget_is_used_up_the_model_is_told_to_give_its_verdict():
    ag, backend = agent([tool(), tool(), verdict("unverifiable", quotes=[], urls=[])], max_calls=2)
    run = ag.check(claim())
    assert len(run.calls) == 2
    assert backend.calls[2][-1]["content"].startswith(BUDGET_USED_UP)
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 1.0


def test_a_model_that_keeps_calling_tools_is_stopped():
    ag, _ = agent([tool(), tool(), tool()], max_calls=2)
    run = ag.check(claim())
    assert len(run.calls) == 2
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    assert "budget of 2 tool calls" in run.verdict.rationale


@pytest.mark.parametrize("max_calls", [4, 8, 12])  # experiment E5's budgets
def test_the_whole_budget_can_be_used(max_calls):
    ag, _ = agent([tool()] * max_calls + [verdict()], max_calls=max_calls)
    run = ag.check(claim())
    assert len(run.calls) == max_calls and run.verdict.label is VerdictLabel.SUPPORTED


def test_a_per_tool_limit_holds_inside_the_agent():
    ag, _ = agent([tool("web_search", query="Germany emissions"),
                   tool("web_search", query="Germany emissions coal"),
                   verdict("refuted_major", quotes=[EMISSIONS], urls=[EMISSIONS_URL])],
                  per_tool={"web_search": 1})
    run = ag.check(claim())
    assert [c.ok for c in run.calls] == [True, False]


def test_each_claim_gets_a_fresh_budget():
    ag, _ = agent([tool(), tool(), verdict(), tool(), verdict()], max_calls=2)
    first, second = ag.check(claim()), ag.check(claim())
    assert len(first.calls) == 2 and len(second.calls) == 1




def test_a_prediction_is_unverifiable_without_any_call():
    ag, backend = agent([])
    run = ag.check(claim("By 2040 nuclear will be the cheapest source.", ClaimKind.PREDICTION))
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.calls == []
    assert backend.calls == []


@pytest.mark.parametrize("mode", FaultyBackend.MODES)
def test_a_broken_model_gives_unverifiable_not_a_crash(mode):
    run = ClaimAgent(FaultyBackend(mode), fake_toolbox()).check(claim())
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    assert "no valid answer" in run.verdict.rationale and run.calls == []



def test_the_system_prompt_lists_the_tools_and_the_budget():
    ag, _ = agent([], max_calls=5)
    assert "- retrieve_evidence(query: string, k: integer)" in ag.system_prompt
    assert "- web_search(query: string, k: integer)" in ag.system_prompt
    assert "at most 5 tool calls" in ag.system_prompt and "$" not in ag.system_prompt


def test_the_named_source_is_passed_on():
    ag, backend = agent([tool(), verdict()])
    ag.check(claim("A 2023 MIT study shows reactors are safe.", source="a 2023 MIT study"))
    assert "The speaker cites: a 2023 MIT study" in backend.calls[0][1]["content"]


@pytest.mark.parametrize("think, switch", [(False, "/no_think"), (True, "/think")])
def test_the_thinking_toggle_ends_every_user_message(think, switch):
    ag, backend = agent([tool(), verdict()], think=think)
    run = ag.check(claim())
    users = [m["content"] for m in run.messages if m["role"] == "user"]
    assert len(users) == 2 and all(u.endswith("\n" + switch) for u in users)
    assert [o["think"] for o in backend.options] == [think, think]  # and through the API




@pytest.mark.parametrize("step, problem", [
    ({"action": "tool"}, 'a "tool" step needs "tool"'),
    ({"action": "verdict", "rationale": "x"}, 'a "verdict" step needs "label"'),
    ({"action": "verdict", "label": "true", "rationale": "x"}, "label"),
    ({"action": "search", "tool": "web_search"}, "action"),
    ({"action": "tool", "tool": "web_search", "reason": "x"}, "Extra inputs are not permitted"),
])
def test_agent_step_rejects_bad_answers(step, problem):
    with pytest.raises(ValidationError, match=problem):
        AgentStep.model_validate(step)




def test_a_verdict_before_any_search_is_sent_back():
    ag, backend = agent([verdict(), tool(), verdict()])
    run = ag.check(claim())
    assert run.verdict.label is VerdictLabel.SUPPORTED and len(run.calls) == 1
    assert backend.calls[1][-1]["content"].startswith(
        "Verdict rejected: call a tool to search for evidence before giving a verdict.")


def test_an_invented_quote_is_sent_back():
    invented = verdict(quotes=["Germany's last reactors closed in December 2023."],
                       urls=["https://example-source.com/germany"])
    ag, backend = agent([tool(), invented, verdict()])
    run = ag.check(claim())
    assert run.verdict.quotes == [SHUTDOWN] and run.verdict.urls == [SHUTDOWN_URL]
    note = backend.calls[2][-1]["content"]
    assert note.startswith("Verdict rejected: a verdict other than unverifiable must quote")


def test_a_wrong_url_next_to_a_real_quote_is_sent_back():
    ag, backend = agent([tool(), verdict(urls=[SHUTDOWN_URL, "https://made-up.org/x"]), verdict()])
    run = ag.check(claim())
    note = backend.calls[2][-1]["content"]
    assert "these were not in any tool result: https://made-up.org/x" in note
    assert run.verdict.urls == [SHUTDOWN_URL]


def test_part_of_a_passage_counts_as_a_quote():
    part = '"germany shut down its last three nuclear reactors"'
    ag, _ = agent([tool(), verdict(quotes=[part])])
    assert ag.check(claim()).verdict.quotes == [part]


def test_after_too_many_rejections_the_claim_is_unverifiable():
    invented = verdict(quotes=["Something no tool ever returned, invented."], urls=[])
    ag, backend = agent([tool()] + [invented] * (MAX_REJECTIONS + 1))
    run = ag.check(claim())
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 0.0
    assert "cited nothing the tools had returned" in run.verdict.rationale
    assert len(backend.calls) == 1 + MAX_REJECTIONS + 1


def test_unverifiable_needs_no_quote_after_a_search():
    ag, _ = agent([tool(query="price of bananas in Peru"), verdict("unverifiable", [], [])])
    run = ag.check(claim("Bananas cost twice as much in Peru as in 2010."))
    assert run.verdict.label is VerdictLabel.UNVERIFIABLE and run.verdict.confidence == 1.0
