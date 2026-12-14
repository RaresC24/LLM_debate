import json

import pytest
from mcp import Client
from mcp.types import TextResourceContents

from arena.database.database import Database
from arena.mcp.resources import build_anonymous_speaker_labels
from arena.models.ledger import DebateSide
from arena.models.policy import AgentRole, AuditOutcome
from arena.services.audit_log import AuditLogService
from arena.services.fake_debate_tools import FAKE_DEBATE_ID
from tests.unit.mcp.test_server import WRITE_TOKEN_SERVICE, build_debate_tools_server

TRANSCRIPT_URI = f"debate://{FAKE_DEBATE_ID}/transcript"
ANONYMISED_TRANSCRIPT_URI = f"debate://{FAKE_DEBATE_ID}/transcript/anonymised"
LEDGER_URI = f"debate://{FAKE_DEBATE_ID}/ledger"


async def read_text(client: Client, uri: str) -> str:
    read_resource_result = await client.read_resource(uri)
    (contents,) = read_resource_result.contents
    assert isinstance(contents, TextResourceContents)
    return contents.text


class TestDebateResources:
    @pytest.mark.asyncio
    async def test_lists_the_debate_resources_static_documents_and_prompts(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            templates = await client.list_resource_templates()
            static_resources = await client.list_resources()
            listed_prompts = await client.list_prompts()

        assert {template.uri_template for template in templates.resource_templates} == {
            "debate://{debate_id}/transcript",
            "debate://{debate_id}/transcript/anonymised",
            "debate://{debate_id}/ledger",
        }
        assert {str(resource.uri) for resource in static_resources.resources} == {
            "arena://rubric",
            "arena://scoring",
        }
        assert {prompt.name for prompt in listed_prompts.prompts} == {
            "debater_v1",
            "verifier_v1",
            "verifier_v2",
            "judge_v1",
        }

    @pytest.mark.asyncio
    async def test_the_transcript_names_each_side(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            transcript = await read_text(client, TRANSCRIPT_URI)

        assert transcript.startswith(f"# Debate {FAKE_DEBATE_ID}\n")
        assert "## Round 1" in transcript
        assert "**PRO** (t1): France gets 80%" in transcript
        assert "**CON** (t2): The PRO side forgets cost" in transcript

    @pytest.mark.asyncio
    async def test_the_anonymised_transcript_hides_the_sides_even_in_the_text(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(
            migrated_database, default_role=AgentRole.JUDGE
        )
        labels = build_anonymous_speaker_labels(FAKE_DEBATE_ID)

        async with Client(server.mcp_server) as client:
            transcript = await read_text(client, ANONYMISED_TRANSCRIPT_URI)

        assert "PRO" not in transcript
        assert "CON" not in transcript
        assert f"**{labels[DebateSide.PRO]}** (t1)" in transcript
        assert f"The {labels[DebateSide.PRO]} side forgets cost" in transcript

    @pytest.mark.asyncio
    async def test_the_judge_cannot_read_the_named_transcript_and_is_audited(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(
            migrated_database, default_role=AgentRole.JUDGE
        )

        async with Client(server.mcp_server) as client:
            with pytest.raises(Exception, match="RESOURCE_NOT_ALLOWED \\(15003\\)"):
                await client.read_resource(TRANSCRIPT_URI)
        (audit_entry,) = await AuditLogService(migrated_database).list_latest(10)

        assert (audit_entry.tool, audit_entry.outcome) == (
            "resource:transcript",
            AuditOutcome.REFUSED,
        )

    @pytest.mark.asyncio
    async def test_an_unknown_debate_is_reported_with_its_code(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            with pytest.raises(Exception, match="DEBATE_NOT_FOUND \\(13001\\)"):
                await client.read_resource("debate://missing/transcript")

    @pytest.mark.asyncio
    async def test_the_ledger_resource_lists_the_checked_claims_as_json(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            await client.call_tool(
                "ledger_add",
                {
                    "debate_id": FAKE_DEBATE_ID,
                    "claim_id": "t1-c1",
                    "turn_id": "t1",
                    "speaker": "PRO",
                    "claim_text": "France gets 80% of its electricity from nuclear.",
                    "verdict": {"label": "Refuted-minor", "rationale": "About 65%."},
                    "idempotency_key": "add-demo-t1-c1",
                    "write_token": WRITE_TOKEN_SERVICE.mint(
                        "ledger_add", (FAKE_DEBATE_ID, "t1-c1")
                    ),
                },
            )
            ledger = json.loads(await read_text(client, LEDGER_URI))

        assert [(entry["claim_id"], entry["verdict"]["label"]) for entry in ledger] == [
            ("t1-c1", "Refuted-minor")
        ]

    @pytest.mark.asyncio
    async def test_the_rubric_and_scoring_rules_are_open_to_every_connection(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database, default_role=None)

        async with Client(server.mcp_server) as client:
            rubric = await read_text(client, "arena://rubric")
            scoring = await read_text(client, "arena://scoring")

        assert rubric.startswith("# Judge rubric (v1)")
        assert "0.6 · rubric_score + 0.4 · factual_score" in scoring


class TestRolePrompts:
    @pytest.mark.asyncio
    async def test_the_debater_prompt_names_the_side_and_the_motion(
        self, migrated_database: Database
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            prompt_result = await client.get_prompt(
                "debater_v1", {"motion": "Ban cars in city centres.", "side": "CON"}
            )

        (message,) = prompt_result.messages
        assert message.content.type == "text"
        assert message.content.text.startswith(
            "You are a debater arguing the CON side of the motion: "
            '"Ban cars in city centres."'
        )

    @pytest.mark.parametrize(
        ("prompt_name", "arguments"),
        [
            ("verifier_v1", {"motion": "M."}),
            ("verifier_v2", {"motion": "M.", "debate_id": "d1"}),
            ("judge_v1", {"motion": "M."}),
        ],
    )
    @pytest.mark.asyncio
    async def test_every_placeholder_of_the_other_prompts_is_filled(
        self, migrated_database: Database, prompt_name: str, arguments: dict[str, str]
    ) -> None:
        server = build_debate_tools_server(migrated_database)

        async with Client(server.mcp_server) as client:
            prompt_result = await client.get_prompt(prompt_name, arguments)

        (message,) = prompt_result.messages
        assert message.content.type == "text"
        assert '"M."' in message.content.text
        assert "$" not in message.content.text


class TestAnonymousSpeakerLabels:
    def test_the_labels_depend_on_the_debate_and_are_stable(self) -> None:
        mappings = {
            build_anonymous_speaker_labels(f"debate-{number}")[DebateSide.PRO]
            for number in range(20)
        }

        assert mappings == {"Speaker 1", "Speaker 2"}
        assert build_anonymous_speaker_labels("d1") == build_anonymous_speaker_labels(
            "d1"
        )
