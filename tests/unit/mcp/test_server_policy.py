from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp import Client
from mcp.types import TextContent

from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.telemetry import TraceRecorder
from arena.mcp.server import DebateToolsServer
from arena.models.policy import AgentRole, AuditOutcome
from arena.models.telemetry import SpanModel, SpanStatus
from arena.services.audit_log import AuditLogService
from tests.unit.mcp.test_server import WRITE_TOKEN_SERVICE, build_debate_tools_server

LEDGER_ADD_ARGUMENTS = {
    "debate_id": "d1",
    "claim_id": "t1-c1",
    "turn_id": "t1",
    "speaker": "PRO",
    "claim_text": "France gets 80% of its electricity from nuclear power.",
    "verdict": {"label": "Refuted-minor", "rationale": "About 65%, not 80%."},
    "idempotency_key": "add-d1-t1-c1",
}


def get_text(content: list[object]) -> str:
    assert isinstance(content[0], TextContent)
    return content[0].text


def build_http_context(headers: dict[str, str]) -> SimpleNamespace:
    """Stands in for the SDK context of a call that came over HTTP."""
    return SimpleNamespace(
        request_context=SimpleNamespace(request=SimpleNamespace(headers=headers))
    )


class TestDebateToolsServerPolicy:
    @pytest.mark.asyncio
    async def test_a_debater_cannot_write_to_the_ledger_and_the_attempt_is_audited(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(
            migrated_database, default_role=AgentRole.DEBATER
        )
        arguments = {
            **LEDGER_ADD_ARGUMENTS,
            "write_token": WRITE_TOKEN_SERVICE.mint("ledger_add", ("d1", "t1-c1")),
        }

        async with Client(server.mcp_server) as client:
            call_tool_result = await client.call_tool("ledger_add", arguments)
        (audit_entry,) = await AuditLogService(migrated_database).list_latest(10)

        assert call_tool_result.is_error
        assert "TOOL_NOT_ALLOWED (18000)" in get_text(list(call_tool_result.content))
        assert audit_entry.role is AgentRole.DEBATER
        assert audit_entry.outcome is AuditOutcome.REFUSED
        assert audit_entry.error_code == "TOOL_NOT_ALLOWED"
        assert "write_token" not in audit_entry.arguments

    @pytest.mark.asyncio
    async def test_the_judge_cannot_read_web_pages(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(
            migrated_database, default_role=AgentRole.JUDGE
        )

        async with Client(server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "fetch_page", {"url": "https://example.org/web/flamanville-3"}
            )

        assert call_tool_result.is_error
        assert "TOOL_NOT_ALLOWED" in get_text(list(call_tool_result.content))

    @pytest.mark.asyncio
    async def test_a_write_without_a_token_is_refused_and_audited(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "ledger_add", LEDGER_ADD_ARGUMENTS
            )
            ledger_result = await client.call_tool("get_ledger", {"debate_id": "d1"})
        (audit_entry,) = await AuditLogService(migrated_database).list_latest(10)

        assert "WRITE_TOKEN_INVALID (18002)" in get_text(list(call_tool_result.content))
        assert ledger_result.structured_content == {"result": []}
        assert (audit_entry.outcome, audit_entry.scope) == (
            AuditOutcome.REFUSED,
            "d1/t1-c1",
        )

    @pytest.mark.asyncio
    async def test_a_token_for_another_claim_is_refused(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)
        arguments = {
            **LEDGER_ADD_ARGUMENTS,
            "write_token": WRITE_TOKEN_SERVICE.mint("ledger_add", ("d1", "t9-c9")),
        }

        async with Client(server.mcp_server) as client:
            call_tool_result = await client.call_tool("ledger_add", arguments)

        assert call_tool_result.is_error
        assert "not signed for this write" in get_text(list(call_tool_result.content))

    @pytest.mark.asyncio
    async def test_a_signed_write_succeeds_and_is_audited(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)
        arguments = {
            **LEDGER_ADD_ARGUMENTS,
            "write_token": WRITE_TOKEN_SERVICE.mint("ledger_add", ("d1", "t1-c1")),
        }

        async with Client(server.mcp_server) as client:
            call_tool_result = await client.call_tool("ledger_add", arguments)
            await client.call_tool("get_ledger", {"debate_id": "d1"})
        audit_entries = await AuditLogService(migrated_database).list_latest(10)

        assert not call_tool_result.is_error
        # Only the write is audited, not the read after it.
        assert [(entry.tool, entry.outcome) for entry in audit_entries] == [
            ("ledger_add", AuditOutcome.ALLOWED)
        ]

    @pytest.mark.asyncio
    async def test_a_failed_signed_write_is_audited_as_failed(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            await client.call_tool(
                "ingest",
                {
                    "url": "https://example.org/missing",
                    "motion_id": "m1",
                    "write_token": WRITE_TOKEN_SERVICE.mint(
                        "ingest", ("m1", "https://example.org/missing")
                    ),
                },
            )
        (audit_entry,) = await AuditLogService(migrated_database).list_latest(10)

        assert (audit_entry.outcome, audit_entry.error_code) == (
            AuditOutcome.FAILED,
            "EXTERNAL_REQUEST_FAILED",
        )

    @pytest.mark.asyncio
    async def test_a_connection_without_a_role_may_only_check_health(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database, default_role=None)

        async with Client(server.mcp_server) as client:
            call_tool_result = await client.call_tool("get_ledger", {"debate_id": "d1"})

        assert "ROLE_UNKNOWN (18001)" in get_text(list(call_tool_result.content))


class TestResolveRole:
    @pytest.fixture
    def server(self, migrated_database: Database) -> DebateToolsServer:
        return build_debate_tools_server(
            migrated_database, default_role=AgentRole.DEBATER
        )

    def test_the_http_role_header_wins_over_the_default_role(
        self, server: DebateToolsServer
    ) -> None:
        context = build_http_context({"x-debate-role": " Judge "})

        assert server._resolve_role(context) is AgentRole.JUDGE

    def test_without_the_header_the_default_role_is_used(
        self, server: DebateToolsServer
    ) -> None:
        assert server._resolve_role(build_http_context({})) is AgentRole.DEBATER
        assert server._resolve_role(None) is AgentRole.DEBATER

    def test_an_unknown_role_in_the_header_is_refused(
        self, server: DebateToolsServer
    ) -> None:
        with pytest.raises(AppException) as error:
            server._resolve_role(build_http_context({"x-debate-role": "admin"}))

        assert error.value.error_code == AppErrorCode.ROLE_UNKNOWN


class TestToolTraces:
    @pytest.mark.asyncio
    async def test_every_tool_call_is_traced_with_the_role_and_outcome(
        self, migrated_database: Database, tmp_path: Path
    ) -> None:
        trace_path = tmp_path / "trace.jsonl"
        trace_recorder = TraceRecorder(trace_path)
        server = build_debate_tools_server(
            migrated_database,
            default_role=AgentRole.JUDGE,
            trace_recorder=trace_recorder,
        )

        async with Client(server.mcp_server) as client:
            await client.call_tool("get_ledger", {"debate_id": "d1"})
            await client.call_tool("fetch_page", {"url": "https://example.org/a"})
        trace_recorder.close()

        spans = [
            SpanModel.model_validate_json(line)
            for line in trace_path.read_text().splitlines()
        ]
        assert [
            (span.name, span.role, span.debate_id, span.status, span.error_code)
            for span in spans
        ] == [
            ("get_ledger", "judge", "d1", SpanStatus.OK, None),
            ("fetch_page", "judge", None, SpanStatus.ERROR, "TOOL_NOT_ALLOWED"),
        ]
