from unittest.mock import AsyncMock, MagicMock

import pytest
from mcp import Client
from mcp.types import TextContent
from pydantic import SecretStr

from arena.database.database import Database
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.helper.telemetry import TraceRecorder
from arena.mcp.server import DebateToolsServer
from arena.models.health import HealthResponseModel
from arena.models.policy import AgentRole
from arena.services.access_policy import AccessPolicy
from arena.services.audit_log import AuditLogService
from arena.services.fake_debate_tools import (
    FAKE_MOTION_ID,
    build_fake_debate_tool_backends,
)
from arena.services.ledger import LedgerService
from arena.services.source_log import SourceLog
from arena.services.write_token import WriteTokenService

CHECK_HEALTH_TOOL = "check_health"
DEBATE_TOOL_NAMES = {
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
GERMANY_EMISSIONS_URL = "https://example.org/web/germany-emissions-2023"
WRITE_TOKEN_SERVICE = WriteTokenService(SecretStr("test-secret"), ttl_seconds=600)


def build_debate_tools_server(
    migrated_database: Database,
    health_service_mock: AsyncMock | None = None,
    default_role: AgentRole | None = AgentRole.VERIFIER,
    trace_recorder: TraceRecorder | None = None,
) -> DebateToolsServer:
    """A server over the fakes and a real migrated database, with a test secret."""
    app_context_mock = MagicMock()
    app_context_mock.trace_recorder = trace_recorder or TraceRecorder(None)
    app_context_mock.build_health_service.return_value = health_service_mock
    app_context_mock.debate_tool_backends = build_fake_debate_tool_backends()
    app_context_mock.source_log = SourceLog()
    app_context_mock.build_ledger_service.side_effect = lambda: LedgerService(
        migrated_database
    )
    app_context_mock.build_access_policy.side_effect = lambda: AccessPolicy(
        grounded_debaters=False
    )
    app_context_mock.build_write_token_service.return_value = WRITE_TOKEN_SERVICE
    app_context_mock.build_audit_log_service.side_effect = lambda: AuditLogService(
        migrated_database
    )
    return DebateToolsServer(app_context_mock, default_role)


class TestDebateToolsServer:
    @pytest.fixture
    def health_service_mock(self) -> AsyncMock:
        health_service_mock = AsyncMock()
        health_service_mock.check_health.return_value = HealthResponseModel(
            name="arena-test", version="1.2.3"
        )
        return health_service_mock

    @pytest.fixture
    def debate_tools_server(
        self, health_service_mock: AsyncMock, migrated_database: Database
    ) -> DebateToolsServer:
        return build_debate_tools_server(migrated_database, health_service_mock)

    @staticmethod
    def _get_text(content: list[object]) -> str:
        assert isinstance(content[0], TextContent)
        return content[0].text

    @pytest.mark.asyncio
    async def test_lists_tools_with_their_description_and_no_context_argument(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            list_tools_result = await client.list_tools()

        check_health_tool = next(
            tool for tool in list_tools_result.tools if tool.name == CHECK_HEALTH_TOOL
        )
        assert check_health_tool.description is not None
        assert check_health_tool.description.startswith("Check that the debate tools")
        assert check_health_tool.input_schema["properties"] == {}

    @pytest.mark.asyncio
    async def test_lists_every_debate_tool_with_a_description(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            list_tools_result = await client.list_tools()

        assert {tool.name for tool in list_tools_result.tools} == DEBATE_TOOL_NAMES
        assert all(tool.description for tool in list_tools_result.tools)

    @pytest.mark.asyncio
    async def test_check_health_returns_the_service_answer(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(CHECK_HEALTH_TOOL, {})

        assert not call_tool_result.is_error
        assert call_tool_result.structured_content == {
            "name": "arena-test",
            "version": "1.2.3",
        }

    @pytest.mark.asyncio
    async def test_tool_returns_the_error_code_when_the_service_raises(
        self, debate_tools_server: DebateToolsServer, health_service_mock: AsyncMock
    ) -> None:
        health_service_mock.check_health.side_effect = AppException(
            AppErrorCode.VECTOR_STORE_UNAVAILABLE, details=[{"url": "qdrant"}]
        )

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(CHECK_HEALTH_TOOL, {})

        assert call_tool_result.is_error
        error_text = self._get_text(list(call_tool_result.content))
        assert "VECTOR_STORE_UNAVAILABLE (12000)" in error_text
        assert '[{"url": "qdrant"}]' in error_text

    @pytest.mark.asyncio
    async def test_tool_returns_internal_error_when_the_service_crashes(
        self, debate_tools_server: DebateToolsServer, health_service_mock: AsyncMock
    ) -> None:
        health_service_mock.check_health.side_effect = RuntimeError("secret detail")

        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(CHECK_HEALTH_TOOL, {})

        assert call_tool_result.is_error
        error_text = self._get_text(list(call_tool_result.content))
        assert "INTERNAL_ERROR (10000)" in error_text
        assert "secret detail" not in error_text

    @pytest.mark.asyncio
    async def test_retrieve_evidence_returns_matching_passages_best_first(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "retrieve_evidence",
                {"query": "France nuclear electricity", "motion_id": FAKE_MOTION_ID},
            )

        assert not call_tool_result.is_error
        assert call_tool_result.structured_content is not None
        evidence = call_tool_result.structured_content["result"]
        assert evidence[0]["url"].endswith("/france-electricity-2023")
        assert evidence[0]["source"] == "local"
        assert evidence[0]["published"] == "2024-02-01"

    @pytest.mark.asyncio
    async def test_retrieve_evidence_rejects_too_many_results(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "retrieve_evidence",
                {
                    "query": "France nuclear",
                    "motion_id": FAKE_MOTION_ID,
                    "max_results": 50,
                },
            )

        assert call_tool_result.is_error

    @pytest.mark.asyncio
    async def test_factcheck_lookup_returns_close_fact_checks(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "factcheck_lookup",
                {"claim": "Nuclear plants emit more carbon dioxide than gas"},
            )

        assert call_tool_result.structured_content is not None
        fact_checks = call_tool_result.structured_content["result"]
        assert fact_checks[0]["url"].endswith("/nuclear-carbon")
        assert fact_checks[0]["rating"] == "False"

    @pytest.mark.asyncio
    async def test_a_page_found_on_the_web_and_ingested_becomes_local_evidence(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        query = "Germany power emissions coal"
        async with Client(debate_tools_server.mcp_server) as client:
            before_ingest = await client.call_tool(
                "retrieve_evidence", {"query": query, "motion_id": FAKE_MOTION_ID}
            )
            search_result = await client.call_tool("web_search", {"query": query})
            assert search_result.structured_content is not None
            url = search_result.structured_content["result"][0]["url"]
            page_result = await client.call_tool("fetch_page", {"url": url})
            ingest_result = await client.call_tool(
                "ingest",
                {
                    "url": url,
                    "motion_id": FAKE_MOTION_ID,
                    "write_token": WRITE_TOKEN_SERVICE.mint(
                        "ingest", (FAKE_MOTION_ID, url)
                    ),
                },
            )
            after_ingest = await client.call_tool(
                "retrieve_evidence", {"query": query, "motion_id": FAKE_MOTION_ID}
            )

        assert before_ingest.structured_content == {"result": []}
        assert url == GERMANY_EMISSIONS_URL
        assert page_result.structured_content is not None
        assert "lowest level in decades" in page_result.structured_content["text"]
        assert ingest_result.structured_content == {
            "url": url,
            "motion_id": FAKE_MOTION_ID,
            "chunk_count": 2,
            "already_ingested": False,
        }
        assert after_ingest.structured_content is not None
        assert after_ingest.structured_content["result"][0]["url"] == url

    @pytest.mark.asyncio
    async def test_fetch_page_returns_page_not_found_for_an_unknown_page(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "fetch_page", {"url": "https://example.org/missing"}
            )

        assert call_tool_result.is_error
        error_text = self._get_text(list(call_tool_result.content))
        assert "PAGE_NOT_FOUND (13000)" in error_text
        assert "https://example.org/missing" in error_text

    @pytest.mark.asyncio
    async def test_fetch_page_rejects_an_address_that_is_not_http(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "fetch_page", {"url": "file:///etc/passwd"}
            )

        assert call_tool_result.is_error

    @pytest.mark.asyncio
    async def test_extract_claims_returns_the_turn_claims(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "extract_claims",
                {
                    "turn_id": "t1",
                    "text": "France gets 70% of its power from nuclear. "
                    "I think that is wise.",
                },
            )

        assert call_tool_result.structured_content is not None
        claims = call_tool_result.structured_content["result"]
        assert [claim["claim_id"] for claim in claims] == ["t1-c1"]
        assert claims[0]["has_number"] is True

    @pytest.mark.asyncio
    async def test_a_verdict_is_recorded_found_retracted_and_kept_in_history(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        claim_text = "France gets 80% of its electricity from nuclear power."
        async with Client(debate_tools_server.mcp_server) as client:
            await client.call_tool(
                "retrieve_evidence",
                {
                    "query": "France nuclear electricity",
                    "motion_id": FAKE_MOTION_ID,
                    "debate_id": "d1",
                },
            )
            add_result = await client.call_tool(
                "ledger_add",
                {
                    "debate_id": "d1",
                    "claim_id": "t1-c1",
                    "turn_id": "t1",
                    "speaker": "PRO",
                    "claim_text": claim_text,
                    "verdict": {
                        "label": "Refuted-minor",
                        "quotes": ["about 65% of France's electricity"],
                        "urls": [
                            "https://example.org/evidence/france-electricity-2023"
                        ],
                        "rationale": "About 65%, not 80%.",
                    },
                    "idempotency_key": "add-d1-t1-c1",
                    "write_token": WRITE_TOKEN_SERVICE.mint(
                        "ledger_add", ("d1", "t1-c1")
                    ),
                },
            )
            lookup_result = await client.call_tool(
                "ledger_lookup", {"debate_id": "d1", "claim": claim_text}
            )
            update_result = await client.call_tool(
                "ledger_update",
                {
                    "debate_id": "d1",
                    "claim_id": "t1-c1",
                    "status": "retracted",
                    "reason": "PRO retracted it",
                    "idempotency_key": "retract-d1-t1-c1",
                    "write_token": WRITE_TOKEN_SERVICE.mint(
                        "ledger_update", ("d1", "t1-c1")
                    ),
                },
            )
            ledger_result = await client.call_tool(
                "get_ledger", {"debate_id": "d1", "with_history": True}
            )

        assert not add_result.is_error
        assert lookup_result.structured_content is not None
        assert [
            entry["claim_id"] for entry in lookup_result.structured_content["result"]
        ] == ["t1-c1"]
        assert update_result.structured_content is not None
        assert update_result.structured_content["status"] == "retracted"
        assert ledger_result.structured_content is not None
        (entry,) = ledger_result.structured_content["result"]
        assert [revision["status"] for revision in entry["history"]] == [
            "checked",
            "retracted",
        ]

    @pytest.mark.asyncio
    async def test_ledger_update_returns_not_found_for_an_unknown_claim(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "ledger_update",
                {
                    "debate_id": "d1",
                    "claim_id": "missing",
                    "status": "retracted",
                    "reason": "PRO retracted it",
                    "idempotency_key": "retract-missing",
                    "write_token": WRITE_TOKEN_SERVICE.mint(
                        "ledger_update", ("d1", "missing")
                    ),
                },
            )

        assert call_tool_result.is_error
        assert "LEDGER_ENTRY_NOT_FOUND (14000)" in self._get_text(
            list(call_tool_result.content)
        )

    @pytest.mark.asyncio
    async def test_ledger_add_rejects_an_unknown_label(
        self, debate_tools_server: DebateToolsServer
    ) -> None:
        async with Client(debate_tools_server.mcp_server) as client:
            call_tool_result = await client.call_tool(
                "ledger_add",
                {
                    "debate_id": "d1",
                    "claim_id": "t1-c1",
                    "turn_id": "t1",
                    "speaker": "PRO",
                    "claim_text": "A claim.",
                    "verdict": {"label": "Probably true", "rationale": "Hunch."},
                    "idempotency_key": "add-d1-t1-c1",
                },
            )

        assert call_tool_result.is_error
