import json
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from mcp import Client
from qdrant_client import AsyncQdrantClient

from arena.app_context import AppContext
from arena.cli.app import CommandLineApp
from arena.config.settings import AppSettings, VectorStoreSettings, get_settings
from arena.helper.llm_client import LlmClient
from arena.mcp.server import DebateToolsServer
from arena.models.safety import AgentRole
from arena.rag.chunking import chunk_spans
from arena.rag.constants import VECTOR_SIZE
from arena.rag.embeddings import WORD, Embedding, sparse_vector
from arena.rag.ingest import Ingestion
from arena.rag.models import (
    Chunking,
    Corpus,
    Document,
    Method,
    SearchFilters,
    SearchRequest,
)
from arena.rag.retrieve import Retrieval
from arena.rag.settings import RagSettings
from arena.rag.store import EvidenceStore

SOLAR_URL = "https://energy.example/solar"
RAIL_URL = "https://transport.example/rail"
SOLAR = "Solar output peaked at noon. Heavy clouds reduced generation later."
RAIL = "Electric rail services carry passengers across the city."
FIXTURES = Path(__file__).parents[2] / "fixtures" / "rag"


class FixtureEmbedder:
    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return [word.span() for word in WORD.finditer(text)]

    def encode(self, texts: Sequence[str], *, query: bool = False) -> list[Embedding]:
        rows = []
        for text in texts:
            is_solar = "solar" in text.lower()
            dense = [float(is_solar), float(not is_solar), *([0.0] * (VECTOR_SIZE - 2))]
            rows.append(Embedding(dense, sparse_vector({int(is_solar): 1.0})))
        return rows


class FixtureReranker:
    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        return [0.9 if "noon" in passage else 0.1 for passage in passages]


@pytest.mark.asyncio
async def test_every_method_reads_persisted_qdrant_evidence(tmp_path: Path) -> None:
    settings = RagSettings(chunker=Chunking.FIXED)
    embedder, reranker = FixtureEmbedder(), FixtureReranker()
    llm = AsyncMock(spec=LlmClient)
    llm.complete.return_value = "Hypothetical solar output is high around midday."
    db_path = str(tmp_path / "vectors")

    writer = AsyncQdrantClient(path=db_path)
    try:
        store = EvidenceStore(writer, settings, embedded=True)
        ingestion = Ingestion(store, embedder, settings)
        solar = Document.model_validate(
            {
                "url": SOLAR_URL,
                "text": SOLAR,
                "motion": "clean-energy",
                "published_at": "2026-02-01",
            }
        )
        rail = Document(
            url=RAIL_URL,
            text=RAIL,
            motion="transport",
        )
        original = await ingestion.ingest(solar)
        repeated = await ingestion.ingest(solar)
        assert original.document_id == repeated.document_id
        assert repeated.status == "duplicate"
        assert await store.chunk_count(Corpus.EVIDENCE, original.document_id) == 1
        assert (await ingestion.ingest(rail)).status == "indexed"
        factcheck = Document(
            url="https://checks.example/solar",
            text="The network operator's records confirm the peak.",
            claim="Solar output peaked at noon.",
            verdict="Supported",
        )
        await ingestion.ingest(factcheck, Corpus.FACTCHECKS)
    finally:
        await writer.close()

    reader = AsyncQdrantClient(path=db_path)
    try:
        retrieval = Retrieval(
            EvidenceStore(reader, settings, embedded=True),
            embedder,
            reranker,
            llm,
            settings,
        )
        for method in Method:
            result = await retrieval.search(
                SearchRequest(query="solar noon", method=method, limit=1)
            )
            hit = result.evidence[0]
            assert hit.url == SOLAR_URL
            assert hit.text == SOLAR[hit.start : hit.end]
            assert hit.domain == "energy.example"
            assert not result.needs_web
            if method is Method.CORRECTIVE:
                assert hit.text == "Solar output peaked at noon."
        llm.complete.assert_awaited_once()

        filtered = SearchRequest.model_validate(
            {
                "query": "solar",
                "method": "r2",
                "filters": {
                    "motion": "clean-energy",
                    "domain": "ENERGY.EXAMPLE",
                    "published_from": "2026-01-01",
                    "published_to": "2026-03-01",
                },
            }
        )
        assert [hit.url for hit in (await retrieval.search(filtered)).evidence] == [
            SOLAR_URL
        ]
        blocked = filtered.model_copy(update={"filters": SearchFilters(domain="none")})
        assert (await retrieval.search(blocked)).evidence == []
        correction = SearchRequest(
            query="rail",
            method=Method.CORRECTIVE,
            filters=SearchFilters(motion="transport"),
        )
        corrected = await retrieval.search(correction)
        assert corrected.needs_web and not corrected.evidence
        checks = await retrieval.search(
            SearchRequest(
                query="solar noon", corpus=Corpus.FACTCHECKS, method=Method.BM25
            )
        )
        assert checks.evidence[0].verdict == "Supported"
    finally:
        await reader.close()


@pytest.mark.asyncio
async def test_mismatched_index_profile_requests_separate_collection() -> None:
    client = AsyncQdrantClient(":memory:")
    try:
        await EvidenceStore(client, RagSettings(), embedded=True).ready(
            Corpus.EVIDENCE, create=True
        )
        qwen = EvidenceStore(
            client, RagSettings(embedding_model="qwen3-embedding-0.6b"), embedded=True
        )
        with pytest.raises(ValueError, match="RAG__INDEX_PREFIX"):
            await qwen.ready(Corpus.EVIDENCE)
    finally:
        await client.close()


@pytest.mark.parametrize("method", list(Chunking))
def test_chunkers_produce_valid_offsets_and_bound_token_counts(
    method: Chunking,
) -> None:
    embedder = FixtureEmbedder()
    text = "Solar " + "generation " * 520 + "peaked. Electric trains ran all day."
    spans = chunk_spans(text, method, embedder, 0.65)
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    assert all(len(embedder.token_offsets(text[a:b])) <= 512 for a, b in spans)
    if method in {Chunking.FIXED, Chunking.CONTEXTUAL}:
        assert len(embedder.token_offsets(text[spans[1][0] : spans[0][1]])) == 64


def test_cli_ingest_search_and_evaluate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("VECTOR_STORE__LOCAL_PATH", str(tmp_path / "vectors"))
    monkeypatch.setattr("arena.app_context.LocalEmbedder", lambda _: FixtureEmbedder())
    get_settings.cache_clear()
    try:
        commands = CommandLineApp()
        assert (
            commands.run_command(
                ["rag", "ingest", "jsonl", str(FIXTURES / "documents.jsonl")]
            )
            == 0
        )
        assert len(capsys.readouterr().out.splitlines()) == 3
        assert (
            commands.run_command(["rag", "search", "solar noon", "--method", "bm25"])
            == 0
        )
        search = json.loads(capsys.readouterr().out)
        assert search["evidence"][0]["url"] == SOLAR_URL
        assert (
            commands.run_command(
                ["rag", "evaluate", str(FIXTURES / "g2.jsonl"), "--methods", "bm25"]
            )
            == 0
        )
        report = json.loads(capsys.readouterr().out)
        assert report["methods"][0]["recall_at_5"] == 1
        assert report["methods"][0]["ndcg_at_10"] == 1
        assert report["methods"][0]["unanswerable_abstention_rate"] == 1
    finally:
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_mcp_retrieves_persisted_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("arena.app_context.LocalEmbedder", lambda _: FixtureEmbedder())
    settings = AppSettings(vector_store=VectorStoreSettings(local_path=":memory:"))
    async with AppContext.open(settings) as app:
        await app.rag_ingestion.ingest(Document(url=SOLAR_URL, text=SOLAR))
        server = DebateToolsServer(app, AgentRole.VERIFIER)
        async with Client(server.mcp_server) as client:
            result = await client.call_tool(
                "retrieve_evidence",
                {"query": "solar noon", "method": "bm25", "limit": 1},
            )
            factchecks = await client.call_tool("factcheck_lookup", {"query": "solar"})
    assert not result.is_error
    assert result.structured_content is not None
    assert result.structured_content["evidence"][0]["url"] == SOLAR_URL
    assert not factchecks.is_error
    assert factchecks.structured_content is not None
    assert factchecks.structured_content["evidence"] == []
