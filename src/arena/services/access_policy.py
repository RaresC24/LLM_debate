from collections.abc import Mapping
from typing import Any

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.models.policy import AgentRole

READ_ONLY_TOOLS = frozenset({"check_health", "get_ledger"})
VERIFIER_TOOLS = frozenset(
    {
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
    }
)
TRANSCRIPT_RESOURCE = "transcript"
ANONYMISED_TRANSCRIPT_RESOURCE = "transcript_anonymised"
LEDGER_RESOURCE = "ledger"
# The judge sees only the anonymised transcript, so it can't favour a named side.
RESOURCES_BY_ROLE: Mapping[AgentRole, frozenset[str]] = {
    AgentRole.DEBATER: frozenset(
        {TRANSCRIPT_RESOURCE, ANONYMISED_TRANSCRIPT_RESOURCE, LEDGER_RESOURCE}
    ),
    AgentRole.VERIFIER: frozenset(
        {TRANSCRIPT_RESOURCE, ANONYMISED_TRANSCRIPT_RESOURCE, LEDGER_RESOURCE}
    ),
    AgentRole.JUDGE: frozenset({ANONYMISED_TRANSCRIPT_RESOURCE, LEDGER_RESOURCE}),
}
# A write tool and the arguments whose values its write token is signed for, so a
# token for one claim or page can't be used for another.
WRITE_TOOL_SCOPE_ARGUMENTS: Mapping[str, tuple[str, ...]] = {
    "ledger_add": ("debate_id", "claim_id"),
    "ledger_update": ("debate_id", "claim_id"),
    "ingest": ("motion_id", "url"),
}


class AccessPolicy:
    """
    Which role may call which tool. Discovery is not authorization: every client
    sees every tool, and the server checks each call against the caller's role.
    """

    def __init__(self, grounded_debaters: bool) -> None:
        """
        :param grounded_debaters: Let debaters search the local evidence (E8)
        """
        debater_tools = set(READ_ONLY_TOOLS)
        if grounded_debaters:
            debater_tools.add("retrieve_evidence")
        self._tools_by_role: dict[AgentRole, frozenset[str]] = {
            AgentRole.DEBATER: frozenset(debater_tools),
            AgentRole.VERIFIER: VERIFIER_TOOLS,
            AgentRole.JUDGE: READ_ONLY_TOOLS,
        }

    def allowed_tools(self, role: AgentRole) -> frozenset[str]:
        """
        :param role: The caller's role
        :return: The tools that role may call
        """
        return self._tools_by_role[role]

    def check_tool_call(self, role: AgentRole | None, tool: str) -> None:
        """
        Refuse a call the caller's role may not make. `check_health` is open to
        every connection, even one without a role, so a client can test the server.

        :param role: The caller's role; None when the connection has none
        :param tool: The tool called
        :raises AppException: ROLE_UNKNOWN when the connection has no role;
            TOOL_NOT_ALLOWED when the role may not call the tool
        """
        if tool == "check_health":
            return
        if role is None:
            raise AppException(AppErrorCode.ROLE_UNKNOWN, details=[{"tool": tool}])
        if tool not in self._tools_by_role[role]:
            raise AppException(
                AppErrorCode.TOOL_NOT_ALLOWED,
                details=[{"role": role.value, "tool": tool}],
            )

    @staticmethod
    def check_resource_read(role: AgentRole | None, resource: str) -> None:
        """
        Refuse a read the caller's role may not make. The rubric and the scoring
        rules are open to everyone and never checked.

        :param role: The caller's role; None when the connection has none
        :param resource: Name of the debate resource read
        :raises AppException: ROLE_UNKNOWN when the connection has no role;
            RESOURCE_NOT_ALLOWED when the role may not read the resource
        """
        if role is None:
            raise AppException(
                AppErrorCode.ROLE_UNKNOWN, details=[{"resource": resource}]
            )
        if resource not in RESOURCES_BY_ROLE[role]:
            raise AppException(
                AppErrorCode.RESOURCE_NOT_ALLOWED,
                details=[{"role": role.value, "resource": resource}],
            )

    @staticmethod
    def is_write_tool(tool: str) -> bool:
        """
        :param tool: A tool name
        :return: True when calling it needs a write token
        """
        return tool in WRITE_TOOL_SCOPE_ARGUMENTS

    @staticmethod
    def write_scope(tool: str, arguments: Mapping[str, Any]) -> tuple[str, ...]:
        """
        :param tool: A write tool
        :param arguments: The call's arguments
        :return: The argument values the write token must be signed for
        """
        return tuple(
            str(arguments[argument_name])
            for argument_name in WRITE_TOOL_SCOPE_ARGUMENTS[tool]
        )
