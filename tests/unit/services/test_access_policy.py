import pytest

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.policy import AgentRole
from arena.services.access_policy import RESOURCES_BY_ROLE, AccessPolicy

ALL_TOOLS = (
    "check_health",
    "retrieve_evidence",
    "factcheck_lookup",
    "web_search",
    "fetch_page",
    "ingest",
    "extract_claims",
    "ledger_lookup",
    "ledger_add",
    "ledger_update",
    "get_ledger",
)
# The table from the plan: every tool each role may call, and nothing else.
EXPECTED_TOOLS_BY_ROLE = {
    AgentRole.DEBATER: {"check_health", "get_ledger"},
    AgentRole.VERIFIER: set(ALL_TOOLS),
    AgentRole.JUDGE: {"check_health", "get_ledger"},
}


class TestAccessPolicy:
    @pytest.mark.parametrize("role", list(AgentRole))
    @pytest.mark.parametrize("tool", ALL_TOOLS)
    def test_every_role_may_call_exactly_its_tools(
        self, role: AgentRole, tool: str
    ) -> None:
        access_policy = AccessPolicy(grounded_debaters=False)

        if tool in EXPECTED_TOOLS_BY_ROLE[role]:
            access_policy.check_tool_call(role, tool)
        else:
            with pytest.raises(AppException) as error:
                access_policy.check_tool_call(role, tool)
            assert error.value.error_code == AppErrorCode.TOOL_NOT_ALLOWED
            assert error.value.details == [{"role": role.value, "tool": tool}]

    def test_grounded_debaters_may_also_search_the_local_evidence(self) -> None:
        access_policy = AccessPolicy(grounded_debaters=True)

        assert access_policy.allowed_tools(AgentRole.DEBATER) == {
            "check_health",
            "get_ledger",
            "retrieve_evidence",
        }

    @pytest.mark.parametrize(
        "tool", [tool for tool in ALL_TOOLS if tool != "check_health"]
    )
    def test_a_connection_without_a_role_may_only_check_health(self, tool: str) -> None:
        access_policy = AccessPolicy(grounded_debaters=False)

        access_policy.check_tool_call(None, "check_health")
        with pytest.raises(AppException) as error:
            access_policy.check_tool_call(None, tool)
        assert error.value.error_code == AppErrorCode.ROLE_UNKNOWN

    def test_write_scope_takes_the_target_values_in_order(self) -> None:
        arguments = {"url": "https://example.org/a", "motion_id": "m1", "extra": 1}

        assert AccessPolicy.write_scope("ingest", arguments) == (
            "m1",
            "https://example.org/a",
        )
        assert AccessPolicy.is_write_tool("ingest")
        assert not AccessPolicy.is_write_tool("get_ledger")


class TestResourceReads:
    @pytest.mark.parametrize("role", list(AgentRole))
    @pytest.mark.parametrize(
        "resource", ["transcript", "transcript_anonymised", "ledger"]
    )
    def test_only_the_judge_is_kept_from_the_named_transcript(
        self, role: AgentRole, resource: str
    ) -> None:
        if role is AgentRole.JUDGE and resource == "transcript":
            with pytest.raises(AppException) as error:
                AccessPolicy.check_resource_read(role, resource)
            assert error.value.error_code == AppErrorCode.RESOURCE_NOT_ALLOWED
        else:
            AccessPolicy.check_resource_read(role, resource)
        assert set(RESOURCES_BY_ROLE) == set(AgentRole)

    def test_a_connection_without_a_role_reads_no_debate_resource(self) -> None:
        with pytest.raises(AppException) as error:
            AccessPolicy.check_resource_read(None, "ledger")

        assert error.value.error_code == AppErrorCode.ROLE_UNKNOWN
