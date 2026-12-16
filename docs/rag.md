# Part 2 · Ingestion and retrieval

## Setup

Run these commands from the `LLM_debate` checkout. In PyCharm, use this
checkout's `.venv` interpreter. The import root is `src`, so Python imports
`arena.rag`, for example `from arena.rag.models import SearchRequest`.

```powershell
uv sync --locked --extra rag
docker compose -f dev/docker-compose.yaml up -d --wait
uv run --locked python -m arena.rag init
```

Ingestion and learned retrieval load the BGE-M3 model on first use. R3 and R7
also load BGE reranker v2 M3. The first run downloads the weights. Set
`RAG__DEVICE=cpu` for CPU inference or `RAG__DEVICE=cuda:0` for a compatible
PyTorch CUDA installation. R6 additionally needs the main app's OpenAI-compatible
LLM endpoint and `RAG__HYDE_MODEL` served there.

The default Qdrant URL is `http://localhost:6333`. For a persistent, single-process
local database without Docker, set `$env:VECTOR_STORE__LOCAL_PATH = 'var/qdrant'`.
Embedded Qdrant uses exact search. A Qdrant server provides HNSW, real payload
indexes, snapshots, and concurrent client access.

## Index and retrieve

```powershell
uv run --locked --extra rag python -m arena.rag ingest jsonl tests/fixtures/rag/documents.jsonl
uv run --locked --extra rag python -m arena.rag search "When did solar output peak?" --method r3 --motion energy
uv run --locked python -m arena.rag search "solar" --method bm25 --published-from 2026-01-01
```

The JSONL document fields are `url`, `text`, and optional `title`, `domain`,
`motion`, and ISO `published_at`. P1 may also send `source_url`, `content`, or
`motion_id`. The `factchecks` corpus accepts the checked `claim` and `verdict`.
The `ledger` vector corpus requires `debate_id` for ingestion and search.
P3 owns the authoritative SQLite ledger and its revision history.

```powershell
uv run --locked --extra rag python -m arena.rag ingest url https://example.org/article --motion energy
uv run --locked --extra rag python -m arena.rag ingest file .\article.txt --source-url https://example.org/article
uv run --locked --extra rag python -m arena.rag ingest text "Solar output peaked at noon." --source-url https://example.org/report
uv run --locked --extra rag python -m arena.rag ingest jsonl .\factchecks.jsonl --corpus factchecks
uv run --locked python -m arena.rag snapshot evidence
```

URL ingestion accepts HTML and text. Text files use UTF-8. Each result includes
the source URL, date when available, and offsets into the normalized document.
Exact and MinHash deduplication operate within a motion and source domain, with
fact-check and ledger metadata included in their respective scopes. Each Qdrant
collection records its index profile so queries cannot mix incompatible embeddings.

| Method | Behavior |
|---|---|
| `bm25` | Keyword scoring with Qdrant corpus IDF and a configurable average chunk length |
| `r1` | Dense cosine nearest neighbors |
| `r2` | Dense and BGE sparse retrieval fused by Qdrant RRF at k=60 |
| `r3` | R2 candidates scored by the cross-encoder, five results by default |
| `r6` | Generate a hypothetical passage and use its dense embedding to find real sources |
| `r7` | Score sentence strips from the R2 candidates and signal `needs_web` if none pass |

The MCP tools `retrieve_evidence` and `factcheck_lookup` expose read-only retrieval
through the existing server. Verifier C owns query decomposition, agentic routing,
and the decision to use web search. The `ingest` CLI is for operators and P1 imports.

Python callers can use the same service through the app context:

```python
from arena.app_context import AppContext
from arena.config.settings import get_settings
from arena.rag.models import Method, SearchFilters, SearchRequest


async def find_energy_evidence(query: str):
    request = SearchRequest(
        query=query,
        method=Method.RERANK,
        filters=SearchFilters(motion="energy"),
    )
    async with AppContext.open(get_settings()) as app:
        return await app.rag_retrieval.search(request)
```

## Run G2 experiments

```powershell
uv run --locked --extra rag python -m arena.rag pool tests/fixtures/rag/g2.jsonl --methods bm25 r1 r2 r3 r7
uv run --locked --extra rag python -m arena.rag evaluate tests/fixtures/rag/g2.jsonl --experiment E3 --methods bm25 r1 r2 r3 r7
```

The shipped data is synthetic for smoke checks. For measured G2 results, pool
candidates on dev and test questions, have two reviewers confirm URL and quote
spans, and record their identifiers in `annotators`. Use `relevant: []` for queries
confirmed to be unanswerable. Keep tuning on the dev split and report the held-out
test split. The evaluator reports Recall@5, MRR, nDCG@10, latency including model
loading on the first query, and abstention on unanswerable queries.

- **E1** indexes the same corpus with `RAG__CHUNKER` set to `fixed`,
  `sentence-window`, `semantic`, or `contextual`. Give each index its own
  `RAG__INDEX_PREFIX` and evaluate each with the same model, method, and judgments.
- **E2** compares `bge-m3` and `qwen3-embedding-0.6b` in separate prefixes with
  the same chunker. Use `r1` to compare the dense models. The hybrid method keeps
  BGE-M3's sparse weights for both profiles.
- **E3** uses a single index with `--methods bm25 r1 r2 r3 r6 r7`. Start the configured
  LLM server before including R6.

## How a document becomes evidence

Take the document “Solar output peaked at noon. Heavy clouds reduced generation later.”
The CLI converts it to a `Document` with its URL and source metadata. Ingestion
normalizes it, checks the collection for duplicates, and maps each chunk to a
character range in the normalized document. It stores the passage and its vectors
in Qdrant. A query like “When did solar output peak?” searches those vectors and
returns the stored passage with its source. With R7, the result can be shortened
to the first sentence while retaining its location in the original chunk and document.

Qdrant stores three named representations on each point. The `dense` vector
represents meaning, the `sparse` vector holds BGE-M3's learned token weights,
and `bm25` holds keyword term-frequency weights. R2 fuses `dense` and `sparse`.
The BM25 baseline searches the separate `bm25` field. Source details and offsets
live in the point payload so they can be returned with any of the methods.

## Complete model examples

These Python examples follow one report from ingestion through a search and
an evaluation. Run the blocks in order. The scores and timings are sample data.
For any Pydantic instance below, call `model_dump(mode="json")` to see all
fields as a dictionary, including nested models. Its enum values and dates are
converted to JSON-friendly strings.

### SourceMetadata, Document, Chunk, Evidence and IngestResult

```python
from uuid import NAMESPACE_URL, uuid5

from arena.rag.ingest import IngestResult
from arena.rag.models import Chunk, Document, Evidence, SourceMetadata

source = SourceMetadata(
    url="https://example.org/solar-report",
    title="Solar output report",
    domain="example.org",
    motion="energy",
    debate_id="debate-01",
    published_at="2026-01-15T12:00:00Z",
    claim=None,
    verdict=None,
)

document = Document(
    **source.model_dump(),
    text="Solar output peaked at noon. Heavy clouds reduced generation later.",
)

# Illustrative document ID. Ingestion derives the real ID from scope and content.
document_id = "2886e805-5454-5c0b-b441-f2ca608915b3"
quote = "Solar output peaked at noon."
start, end = 0, len(quote)
chunk = Chunk(
    **source.model_dump(),
    point_id=str(uuid5(NAMESPACE_URL, f"{document_id}:{start}:{end}")),
    document_id=document_id,
    chunk_index=0,
    text=document.text[start:end],
    start=start,
    end=end,
)

evidence = Evidence(
    **chunk.model_dump(),
    score=0.93,
    retrieval_score=0.0328,
)

ingest_result = IngestResult(
    status="indexed",
    document_id=document_id,
    chunks=2,
)
```

`Document` adds full text to the source metadata. `Chunk` adds a passage ID,
document ID, passage text, and offsets. The end offset is exclusive, so
`document.text[chunk.start:chunk.end]` yields the passage in this example.
`Evidence` adds the final score and, after reranking, the initial retrieval
score. `IngestResult` reports the number of passages in the indexed or
existing document.

### Corpus, Chunking, Method, SearchFilters, SearchRequest and SearchResult

```python
from arena.rag.models import (
    Chunking,
    Corpus,
    Method,
    SearchFilters,
    SearchRequest,
    SearchResult,
)

filters = SearchFilters(
    motion="energy",
    domain="example.org",
    debate_id="debate-01",
    published_from="2026-01-01T00:00:00Z",
    published_to="2026-01-31T23:59:59Z",
)

request = SearchRequest(
    query="When did solar output peak?",
    corpus=Corpus.EVIDENCE,
    method=Method.RERANK,
    limit=5,
    filters=filters,
)

search_result = SearchResult(
    method=Method.RERANK,
    evidence=[evidence],
    needs_web=False,
)
```

`Corpus.EVIDENCE` selects the evidence collection. `Method.RERANK` selects
R3. `SearchFilters` contains exact matches and an inclusive publication date
range. `SearchResult.evidence` contains the complete `Evidence` instance built
above. `Chunking.SENTENCE_WINDOW` in the settings below selects the chunking
strategy used at ingestion.

### RagSettings and Embedding

```python
from qdrant_client import models

from arena.rag.embeddings import Embedding
from arena.rag.settings import RagSettings

profile = RagSettings(
    embedding_model="bge-m3",
    chunker=Chunking.SENTENCE_WINDOW,
    index_prefix="",
    device="cpu",
    model_batch_size=8,
    embedding_cache_size=2048,
    semantic_threshold=0.65,
    corrective_threshold=0.5,
    hnsw_m=16,
    hnsw_ef_construct=128,
    hnsw_ef=96,
    bm25_average_length=256,
    hyde_model="qwen3:4b",
)

# A dimensionally complete example with synthetic values.
embedding = Embedding(
    dense=[0.6, 0.8] + [0.0] * 1022,
    sparse=models.SparseVector(indices=[12, 91], values=[0.8, 0.5]),
)
```

`Embedding` is a frozen dataclass. Its fields cannot be reassigned, but the
list in `dense` is still mutable. `SearchFilters` uses Pydantic's frozen
configuration to prevent field reassignment. Create a new `SearchFilters`
instance to change the criteria.

### EvaluationQuery, JudgedSpan, JudgedQuery, PooledPassage and CandidatePool

```python
from arena.rag.evaluation import (
    CandidatePool,
    EvaluationQuery,
    JudgedQuery,
    JudgedSpan,
    PooledPassage,
)

case = EvaluationQuery(
    id="solar-01",
    split="test",
    **request.model_dump(),
)

gold_span = JudgedSpan(
    url=source.url,
    quote=quote,
    relevance=3,
    annotators=["reviewer-1", "reviewer-2"],
)

judged_case = JudgedQuery(
    **case.model_dump(),
    relevant=[gold_span],
)

pooled_passage = PooledPassage(
    url=source.url,
    quote=quote,
    start=start,
    end=end,
    ranks={Method.DENSE: 2, Method.RERANK: 1},
)

pool = CandidatePool(
    id=case.id,
    query=case.query,
    split=case.split,
    corpus=case.corpus,
    filters=filters,
    candidates=[pooled_passage],
)
```

`EvaluationQuery` adds a case ID and split to the search request. A pool
records what the retrieval methods found and where each ranked it. A judged
query records the expected quotes supplied by reviewers. An empty
`JudgedQuery.relevant` list marks a confirmed unanswerable query.

### RankingMetrics, EvaluationRow, MethodReport and EvaluationReport

```python
from arena.rag.evaluation import (
    EvaluationReport,
    EvaluationRow,
    MethodReport,
    RankingMetrics,
)

metrics = RankingMetrics(
    recall_at_5=1.0,
    reciprocal_rank=1.0,
    ndcg_at_10=1.0,
)

row = EvaluationRow(
    id=judged_case.id,
    latency_ms=42.0,
    metrics=metrics,
    abstained=False,
    needs_web=False,
)

method_report = MethodReport(
    method=Method.RERANK,
    recall_at_5=1.0,
    mrr=1.0,
    ndcg_at_10=1.0,
    median_latency_ms=42.0,
    p95_latency_ms=42.0,
    unanswerable_abstention_rate=None,
    queries=[row],
)

report = EvaluationReport(
    experiment="E3",
    split="test",
    profile=profile,
    methods=[method_report],
)
```

In this example, the only judged quote appears at rank one, so all three
ranking metrics are 1.0. The report nests the index profile, the per-method
summary, the per-query row, and its metrics. For a query confirmed
unanswerable, the evaluator writes `metrics=None` and uses `abstained` to
record whether retrieval returned zero hits.

## Function reference

### Package entry point, settings, and constants

[`__init__.py`](../src/arena/rag/__init__.py) marks the package.
[`__main__.py`](../src/arena/rag/__main__.py) makes `python -m arena.rag` delegate
to the existing arena CLI with `rag` as the first argument. It uses the same
configuration, logging, and app context as `python -m arena.main rag`.
[`RagSettings`](../src/arena/rag/settings.py) validates model selection, chunking,
collection prefix, device, model batch and cache sizes, ranking thresholds, and
Qdrant search parameters. [`constants.py`](../src/arena/rag/constants.py) defines
the defaults and vector names used by those modules. These four files define no
package-specific functions.

### Input and validation

[`models.py`](../src/arena/rag/models.py) defines the records passed between stages.
`Document` models a whole source. `Chunk` adds a point ID, document ID, index, and
character offsets. `Evidence` adds ranking scores. `SearchRequest` identifies the
query, corpus, filters, method, and limit. `SearchResult` returns the evidence and
the optional `needs_web` signal.

- `utc_date(value)` preserves `None`, treats a timestamp without a time zone as
  already UTC, and converts timestamps with an offset to UTC. The store can thus
  compare publication dates consistently.
- `SourceMetadata.normalize_date()` applies that conversion to `published_at`
  at document or result validation time.
- `SourceMetadata.normalize_source()` derives the lowercase domain from the
  URL's hostname. For a source with no hostname, such as a file or text URN, it
  uses the supplied domain if present.
- `SearchFilters.normalize_date()` applies the same UTC rule to the two requested
  date bounds. `SearchFilters.validate_order()` rejects a lower bound later
  than the upper bound. Qdrant applies the bounds inclusively.
- `SearchRequest.require_ledger_scope()` requires a debate ID when searching the
  vector ledger, so a ledger query is scoped to one debate.

[`sources.py`](../src/arena/rag/sources.py) adapts files, text, and HTTP responses
to the input records.

- `read_jsonl(path, model)` streams one JSON object per nonblank line and validates
  it with the requested Pydantic model. It accepts a UTF-8 BOM and reports the
  filename and line number if a row is invalid. The same reader supports ingestion
  documents and G2 queries.
- `_PageText.__init__()` prepares separate title and body buffers and tracks
  hidden elements while parsing HTML.
- `_PageText.handle_starttag()` enters title or hidden sections and inserts
  spaces at selected block boundaries to keep adjacent text from running together.
- `_PageText.handle_endtag()` exits the current hidden section or the title.
- `_PageText.handle_data()` collects title text separately and appends visible
  text to the body.
- `text_document(text, metadata)` wraps supplied text in a validated `Document`.
  Without a citation URL, it derives a stable `urn:arena:text:` ID from a SHA-256
  hash of the supplied text.
- `fetch_document(http_client, url, metadata)` follows up to five HTTP redirects,
  validates the URL on each hop, and fetches through the shared HTTP client. It
  parses HTML into title and text, or takes a `text/*` response as supplied.
  The resulting document uses the final URL unless the caller overrides it.

### Splitting the document

Functions in [`chunking.py`](../src/arena/rag/chunking.py) work in half-open
character ranges. Given `(start, end)`, `text[start:end]` is the passage.
Tokenizer offsets let the code enforce token sizes while preserving character
positions for citations.

- `sentence_spans(text)` finds boundaries after sentence punctuation followed
  by whitespace, or at a blank paragraph break. It returns nonempty ranges and
  supplies sentence boundaries for both chunking and R7. This is a rule-based
  splitter, so abbreviations can produce extra boundaries.
- `_fixed(offsets, text_length)` slices token offsets into 512-token windows
  with 64 tokens of overlap. The next complete window starts 448 tokens after
  the last one. It preserves the beginning and end of the input.
- `_bound(text, span, embedder)` checks the token count of a proposed passage.
  If it exceeds 512 tokens, it splits that slice with `_fixed()` and translates
  each result back to document coordinates.
- `_cosine(left, right)` divides the vectors' dot product by the product of their
  norms. It returns zero if either vector has zero norm.
- `_semantic(text, sentences, embedder, threshold)` bounds long sentences, then
  embeds the resulting spans in a batch. It joins adjacent spans while their
  dense embeddings are sufficiently similar and the resulting chunk fits the
  token ceiling. Low similarity marks a possible topic boundary.
- `chunk_spans(text, method, embedder, semantic_threshold)` selects the strategy.
  Fixed and contextual both start from fixed windows. Semantic delegates to
  `_semantic()`. Sentence-window takes each sentence with up to two neighbors
  on either side, drops outer neighbors if needed, and removes identical ranges.
  Contextual headers are added later, by `Ingestion._points()`.

### Embeddings, keyword vectors, and reranking

[`embeddings.py`](../src/arena/rag/embeddings.py) defines the interface between
the pipeline and the learned models. `Embedding` pairs one dense vector with
one learned sparse vector for the same input.

- `Embedder.token_offsets()`, `Embedder.encode()`, and `Reranker.score()` are
  interfaces. They require character offsets for tokens, one embedding per text,
  and one score per query–passage pair, respectively. Test doubles can implement
  the same interface.
- `_library(package)` lazily imports a model dependency. If an import is missing,
  it raises `RAG_MODEL_UNAVAILABLE` with the command for installing the RAG extra.
  Health checks and BM25 queries need no learned model imports.
- `sparse_vector(weights)` sorts the integer feature IDs and emits parallel ID
  and weight arrays in Qdrant's sparse-vector format.
- `bm25_vector(text, average_length, query=...)` case-folds and tokenizes text,
  then hashes terms to stable integer IDs. It assigns unit weights to unique query
  terms. For documents, it weights each term by its frequency with saturation and
  a length adjustment. Qdrant supplies inverse document frequency from the corpus
  when it scores the query.
- `LocalEmbedder.__init__()` stores the configuration and initializes a lock,
  an empty LRU cache, and unloaded model handles.
- `LocalEmbedder.token_offsets(text)` loads the selected dense model's fast
  tokenizer on first use and asks for start and end character positions with
  special tokens removed.
- `LocalEmbedder.encode(texts, query=...)` looks for cached embeddings and batches
  the unique misses. It restores the caller's input order, refreshes the cache
  entries used, and evicts the least recently used ones above the configured
  limit. The key distinguishes queries from documents because Qwen applies a
  prompt to queries.
- `LocalEmbedder._encode(texts, query=...)` executes the actual model calls.
  BGE-M3 always supplies the learned sparse weights and supplies the dense vector
  in the default profile. The Qwen profile replaces just the dense vector, using
  Qwen's query prompt when appropriate. It verifies that the dense vectors have
  1,024 finite values and that sparse weights are finite.
- `LocalReranker.__init__()` configures a lazily loaded cross-encoder and a lock.
- `LocalReranker.score(query, passages)` sends each query and passage together
  through the BGE reranker. The cross-encoder can compare wording directly and
  returns normalized relevance scores in the input order.

### Deduplication and indexing

[`ingest.py`](../src/arena/rag/ingest.py) turns a document into Qdrant points.
This is the write path.

- `normalize_text(text)` applies Unicode NFC normalization, collapses consecutive
  whitespace, and trims the ends. Citation offsets are relative to this result.
- `_permutations()` generates 64 reproducible pairs of coefficients with a fixed
  random seed. Each pair defines one MinHash transformation.
- `fingerprint(text)` makes overlapping four-word groups, hashes them, and keeps
  the minimum under each MinHash transformation. The fraction of signature values
  two documents share approximates how many pieces of wording they have in common.
- `_bands(signature)` breaks the signature into groups of four values and formats
  them as indexable keys. A matching band identifies a candidate for comparison
  against the full signature.
- `_dedup_key(corpus, document)` hashes the scope in which duplicates may be
  considered. Evidence uses motion and domain. Fact-checks also use the claim and
  verdict. Ledger entries additionally use the debate ID and source URL.
- `Ingestion.__init__()` connects the embedder and store to the selected settings
  and creates a lock for ingestion within that service instance.
- `Ingestion.ingest(document, corpus)` validates ledger scope, normalizes the
  document, and derives a reproducible document ID from the scope and content
  hash. It asks Qdrant for candidates sharing a MinHash band. An identical ID or a
  signature match of at least 85% counts as a duplicate when the candidate's
  expected chunk count is present. For new input, it builds the points and
  waits for the store to publish them. The result gives the ID, chunk count,
  and `indexed` or `duplicate` status.
- `Ingestion._points(...)` trims each proposed range and adjusts its offsets
  before constructing the chunk. A UUID derived from the document ID and range
  keeps the point ID stable across retries. The method embeds the passages and
  builds their BM25 vectors. The contextual strategy adds title, date, and motion
  to the text sent for indexing. If a checked claim is present, it can also
  become part of the indexing text. The stored passage stays an excerpt from
  the source. Only the first chunk carries the MinHash metadata for the document.

### Qdrant collections and writes

[`store.py`](../src/arena/rag/store.py) sits between the pipeline and the shared
Qdrant connection.

- `match(key, value)` builds a Qdrant payload equality condition.
- `search_filter(filters)` combines the optional domain, motion, debate, and
  publication-date criteria. Every search also requires `ready=true`, so it
  excludes chunks from an ingestion that has yet to finish.
- `EvidenceStore.__init__()` records the Qdrant client, active settings, and
  embedded mode. It initializes a schema lock and remembers which collections
  have been checked and initialized in the current process.
- `EvidenceStore.name(corpus)` maps the logical corpus to its collection name.
  An experiment with prefix `e1_fixed`, for example, uses `e1_fixed_evidence`.
- `EvidenceStore._profile()` returns the schema version, model, chunker, semantic
  threshold, and BM25 length setting that define the collection's index profile.
- `EvidenceStore.operation(corpus)` is an async context manager. It resolves
  the collection name and translates Qdrant API errors into the application's
  vector-store error with the collection name attached.
- `EvidenceStore.ready(corpus, create=...)` returns whether the collection can
  be used. Ingestion can request creation and payload indexes. Searching an
  absent collection returns `False`. An existing collection with a different
  index profile raises an error so results cannot silently mix model or chunker
  configurations.
- `EvidenceStore._create(name)` declares a cosine dense index, a learned sparse
  vector field, and a BM25 sparse field with Qdrant's IDF modifier. It applies
  the configured HNSW parameters and writes the index profile into collection
  metadata. If another process creates the collection first, the caller still
  checks the resulting profile.
- `EvidenceStore._ensure_indexes(name, applied)` creates missing payload indexes
  for lookup and filtering on the server. Embedded Qdrant evaluates the same
  conditions without these server indexes.
- `EvidenceStore.duplicate_candidates(corpus, key, bands)` pages through ready
  first chunks in the deduplication scope that share at least one MinHash band.
  It reads only the document ID, signature, and expected chunk count.
- `EvidenceStore.chunk_count(corpus, document_id)` counts the points belonging
  to a document. Ingestion compares this count to the first chunk's recorded
  total before skipping a duplicate.
- `EvidenceStore.upsert(corpus, document_id, points)` inserts or updates points
  in batches of 64 using their stable IDs. After all batches complete, it sets
  `ready=true` on that document's points.
- `EvidenceStore.snapshot(corpus)` requests a snapshot of an existing collection
  from a Qdrant server and returns its name. Embedded mode does not support this
  operation.

### Running a search

[`retrieve.py`](../src/arena/rag/retrieve.py) is the read path. It receives
ranked points from Qdrant, converts their payloads into `Evidence`, and applies
method-specific post-processing.

- `Retrieval.__init__()` receives the store, embedder, reranker, shared LLM client,
  and RAG settings. This lets the main app reuse its connections and model cache.
- `Retrieval.search(request)` checks the collection, obtains candidates through
  `_retrieve()`, and applies the next step for R3 or R7. R3 reorders whole
  passages. R7 scores shorter strips and drops those below the relevance threshold.
  The function caps the returned evidence at the requested limit and sets
  `needs_web` for R7 when it has no qualifying strip.
- `Retrieval._retrieve(request)` builds and runs the Qdrant query. BM25 searches
  keyword weights. R1 searches the query's dense vector. R2, R3, and R7 ask for
  dense and learned sparse candidate lists and use Qdrant's reciprocal rank
  fusion with `k=60`. Fusion rewards a point for appearing high in either list,
  without comparing the raw dense and sparse scores. If the sparse representation
  is empty, the dense search still runs. R6 searches the dense embedding of
  the generated hypothetical passage. Every path applies the same payload filters.
- `Retrieval._hypothetical_passage(query)` asks the main app's LLM client for a
  short passage that might answer the query. It rejects a blank answer.
  The generated text is used only to form a search vector. Returned evidence
  comes from Qdrant and retains its real source metadata.
- `Retrieval._rank(query, candidates)` asks the cross-encoder for a score per
  candidate and sorts highest first. The new `score` is the cross-encoder score.
  `retrieval_score` preserves the first-stage Qdrant score.
- `_strips(candidates)` splits the candidate text into sentences, translates
  chunk-relative positions back to document offsets, deduplicates matching ranges
  within a document, and takes up to 120 strips. Each strip keeps the parent
  Qdrant point ID, so the document offsets distinguish multiple strips from
  one point.

### Measuring retrieval

[`evaluation.py`](../src/arena/rag/evaluation.py) compares ranked evidence
against human-judged source spans. The fixtures under `tests/fixtures/rag` are
synthetic examples for testing the workflow.

- `JudgedQuery.unique_spans()` rejects duplicate judgments with the same
  source URL and normalized quote. An explicitly empty `relevant` list marks an
  unanswerable query.
- `pool_candidates(retrieval, case, methods)` runs the same query through each
  selected method and combines the results. It keeps one row per URL, range,
  and passage, and records the rank assigned by each method. Reviewers can use
  this pool to choose and grade relevant source spans.
- `score_ranking(hits, relevant)` matches a judgment when the URL is identical
  and the normalized quote occurs in the evidence text. Each judged span gets
  credit once, even when overlapping chunks repeat it. Recall@5 measures the
  fraction of judged spans found in the first five hits. Reciprocal rank is one
  divided by the first correct rank. nDCG@10 weights the first ten hits by
  relevance grade and rank, then divides by the ideal discounted score.
- `evaluate(retrieval, settings, cases, methods, experiment, split)` selects
  the specified dev or test split, requires unique query IDs, and requests ten
  results per method and query. It records per-query latency, averages ranking
  metrics over answerable queries, and reports empty-result rates separately for
  unanswerable queries. The report includes the active index profile so E1, E2,
  and E3 runs can be compared under known settings.
