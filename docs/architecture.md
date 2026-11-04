# Real-Time Debate & Fact-Checking Arena

**Milestone 2: Architecture** · See also: [Project plan](plan.md)

> Two LLM agents debate a contested motion (PRO vs CON). A **verifier agent** checks their factual claims while the debate runs. Refuted claims cost points and are fed back into the debate, and a **judge agent** produces a winner and a summary.

**Why this is new:** existing work either verifies claims after the fact (SAFE) or lets agents debate without external evidence (MAD). Here, verification happens on every turn and changes both the score and the next turns.

## Overview

```mermaid
flowchart LR
    O[Orchestrator]
    O <--> A[Debaters A and B]
    O <--> C[Verifier C]
    O <--> D[Judge D]
    A --> M[MCP server]
    C --> M
    D --> M
    M --> Q[(Qdrant)]
    M --> W[Web search]
```

| Component | Role |
|---|---|
| **Debaters A / B** | Argue PRO / CON over 3 rounds; retract or defend each refuted claim |
| **Verifier C** | Autonomous agent that decides what to check, where to look and which label to assign |
| **Judge D** | Scores both sides on a rubric from the anonymised transcript and writes the summary |
| **Orchestrator** | Plain code, not an LLM: runs the turns, calculates scores, passes on C's feedback |
| **MCP server** | The only way agents reach data and the web; enforces per-role permissions |

## 1. Problem and data

**Input:** a debate motion, e.g. *"Nuclear energy should replace fossil fuels for electricity generation."*

**Output:** a debate transcript, a **claim ledger** (each checked claim labelled Supported / Refuted / Unverifiable, with sources), and a **verdict** (winner, score breakdown, summary).

### Datasets

| Purpose | Dataset | Why |
|---|---|---|
| Debate motions | **IBM ArgKP-2021**, with Claim Stance as a top-up | Curated, contested motions; ArgKP also lists the expected key points per side |
| Fact-checking evaluation | **AVeriTeC** | Real claims checked against web evidence, which matches our setting |
| Fact-check archive | ClaimReview + AVeriTeC claims not used for evaluation | Lets C reuse professional fact-checks |
| Evidence corpus | Web pages per motion + a Wikipedia subset | Built by our ingestion pipeline |

We use **20–30 motions**, 5 of them for development, and prefer motions that invite factual claims.

### Ingesting new data

```mermaid
flowchart LR
    S[URL / file / text] --> F[Fetch and clean]
    F --> DD{Duplicate?}
    DD -- no --> CH[Chunk]
    CH --> EM[Embed]
    EM --> UP[(Qdrant)]
```

New data enters in three ways:

1. **Research step:** before a debate, an agent searches both sides of the motion and ingests the top results.
2. **Verifier fallback:** when local evidence isn't enough, C searches the web and decides whether a page is worth ingesting.
3. **Manual:** a CLI command for adding documents by hand.

Every chunk stores its source URL, domain and publication date. For reproducible experiments, the evidence store is frozen and web results are cached.

## 2. Golden dataset

Each component is evaluated separately:

| Layer | Question → expected answer | Size | How it's built | Metrics |
|---|---|---|---|---|
| **G1: Claims** | claim → label + evidence | ~300 | ~200 from AVeriTeC + ~100 from our pilot debates | Macro-F1, per-label precision and recall |
| **G2: Retrieval** | query → relevant text spans | ~100 | Pool the top results of our retrieval setups; an LLM proposes, two people confirm | Recall@5, MRR, nDCG@10 |
| **G3: Fabrications** | debate with planted false claims → which should be Refuted | 10 debates × 5 claims | We write false claims of graded difficulty | Detection recall, turns until retraction |
| **G4: Judge** | debate → human winner + rubric scores | 15 debates | 2–3 annotators per debate | Agreement with humans, κ, flip rate |
| **G5: Coverage** | motion → expected key points | ArgKP motions | Taken from ArgKP-2021 | % of key points covered |

**Example G1 item**

```json
{
  "claim": "France generates around 70% of its electricity from nuclear power.",
  "label": "Supported",
  "evidence": [{"url": "https://...", "quote": "...", "date": "2024-..."}],
  "rationale": "Official grid operator data reports a share of about 65–70%.",
  "split": "test"
}
```

**Quality rules**

- **Guideline first:** we define what counts as a factual claim and when a claim is Unverifiable rather than Refuted.
- **Human-checked:** an LLM may propose labels, but people confirm every item. Items we create are double-annotated, targeting κ ≥ 0.6.
- **Separate splits:** 5 motions for development and the rest for test; ~30/70 for G1 and G2. We tune on dev only and report test results.
- **No leaked answers:** G1 claims are kept out of the fact-check archive, and fact-checking sites are blocked during G1 evaluation.
- **AVeriTeC labels:** Not Enough Evidence maps to Unverifiable, and Conflicting Evidence claims are excluded.
- **Spans, not chunk IDs:** G2 marks text spans, because each chunking strategy produces different chunks.

## 3. RAG design

Qdrant holds three collections:

| Collection | Contents | Used for |
|---|---|---|
| `evidence` | Web and Wikipedia chunks, per motion | Verifying claims and grounding arguments |
| `ledger` | Claims already checked in this debate | Reusing verdicts and catching repeated refuted claims |
| `factchecks` | Professional fact-checks | Fast, citable verdicts |

### Chunking

| Strategy | Why compare it |
|---|---|
| **Fixed-size** (512 tokens, 64 overlap) | Standard baseline |
| **Sentence-window** (sentence ±2 neighbours) | Expected winner: claims are atomic facts, so they should match single sentences |
| **Semantic** (split where similarity drops) | Keeps related passages together |

### Embedding model

| Model | Why |
|---|---|
| **BGE-M3** (main) | Gives dense and sparse vectors from one model, so hybrid search needs no separate BM25 index; MIT licence, runs locally |
| **Qwen3-Embedding-0.6B** (comparison) | Newer and small; tests whether it beats BGE-M3 on our data |
| **bge-reranker-v2-m3** (reranker) | Improves precision when agents only see the top passages |

### Vector database: Qdrant

Qdrant has native hybrid search, which fits BGE-M3's two outputs, filtering by motion and date, and snapshots for freezing a store. It also runs locally in Docker.

*Alternatives:* Chroma has weaker hybrid search and filtering, FAISS is a library rather than a database, and pgvector adds Postgres administration for no benefit here.

### RAG approaches

| ID | Approach | Description |
|---|---|---|
| R1 | Naive dense | Embed the claim, take the top-k chunks |
| R2 | Hybrid | Dense + sparse, with reciprocal rank fusion |
| R3 | Hybrid + rerank | R2 top-20 → cross-encoder → top-5 |
| R4 | Query decomposition | C splits a complex claim into sub-questions |
| R5 | Agentic RAG | C judges the evidence, then rewrites the query or goes to the web |

R1–R3 are compared on retrieval quality (G2). R3–R5 are compared on verification accuracy (G1), because R4 and R5 depend on the agent's decisions.

## 4. Agents and tools

### Decisions the verifier makes

C is **not a fixed pipeline**: it runs a tool-calling loop and chooses its own actions, checking up to 4 claims per turn with up to 8 tool calls per claim.

| Decision | Options |
|---|---|
| **What to check** | Factual claim / opinion (skipped) / prediction (Unverifiable) |
| **What comes first** | Numbers and named sources, then other specific claims |
| **Split the claim?** | Check whole / split into sub-claims |
| **Where to look** | Ledger → fact-checks → local evidence → web |
| **Is the evidence enough?** | Decide / rewrite the query / go to the web / give up |
| **Keep a web page?** | Ingest / discard |
| **Verdict** | Supported / Refuted-minor / Refuted-major / Unverifiable, with cited evidence |
| **Feedback** | A short correction with the source, shown to both sides |

```mermaid
flowchart TD
    T[Debater turn] --> X[Extract and pick claims]
    X --> LD{Already in ledger or fact-checks?}
    LD -- yes --> V[Verdict]
    LD -- no --> RE[Search local evidence]
    RE --> SU{Evidence enough?}
    SU -- yes --> V
    SU -- no --> WS[Rewrite query or search the web]
    WS --> SU
    SU -- limit reached --> V
    V --> FB[Save to ledger and give feedback]
```

**Fabricated sources:** an invented citation rarely has evidence against it, so it would normally end as Unverifiable and cost nothing. If a claim names a specific source and C finds no trace of it after a web search, C labels it **Refuted-major**. The debater can overturn this by supplying the source.

### Debate round

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant A as Debater
    participant C as Verifier C
    O->>A: Motion, transcript, feedback
    A-->>O: Turn + responses to refuted claims
    O->>C: Verify the turn
    C-->>O: Verdicts + feedback
    O->>O: Update scores
    Note over O,A: The other debater goes next
```

After each refuted claim, the debater must **retract** it or **defend** it once, and C then re-checks the defence. After round 3, each side gets a short statement to respond to its last refuted claims.

The judge scores the anonymised transcript **without the ledger**, so facts aren't counted twice. It only receives the ledger afterwards, to write the summary.

### Scoring

```text
final_score   = 0.6 · rubric_score + 0.4 · factual_score      (both 0–100)
factual_score = max(0, 100 − 10 · penalty_points)
```

| Outcome | Penalty points |
|---|---|
| Refuted-minor | 1 |
| Refuted-major | 3 |
| Retracted | Half the penalty |
| Overturned on defence | 0 |
| Supported, Unverifiable or not checked | 0 |

Supported claims earn nothing, so a debater can't score by listing easy facts.

### MCP server

One Python server, **`debate-tools`**, built with the official MCP SDK (FastMCP). Agents never access Qdrant or the search API directly, and the judge has read-only access to resources.

| Tool | Description | A/B | C |
|---|---|:-:|:-:|
| `retrieve_evidence` | Hybrid search + rerank | ✓* | ✓ |
| `factcheck_lookup` | Search existing fact-checks | | ✓ |
| `web_search`, `fetch_page` | Search the web and read a page | | ✓ |
| `ingest` | Run the ingestion pipeline | | ✓ |
| `extract_claims` | Split a turn into factual claims | | ✓ |
| `ledger_lookup`, `ledger_add`, `ledger_update` | Find and record verdicts | | ✓ |
| `get_ledger` | Read the ledger | ✓ | ✓ |

\* only in the "grounded debaters" setting (E8).

**Resources:** transcript, ledger, rubric and scoring rules. **Prompts:** versioned templates for each role.

**Why MCP**

- **Model-agnostic:** every model uses the same tools, so swapping a model changes no tool code.
- **Separation:** the RAG setup can change without touching the agents.
- **Access control:** the server enforces the rules, so the judge can't search the web and debaters can't write verdicts.
- **Safer evidence:** the server rejects verdicts whose quotes aren't in a retrieved source. Web page text is treated as data, never as instructions.

## 5. Model choices

All agent models are **small open-weight models** served locally with **Ollama**, with vLLM as a fallback if it's too slow.

| Role | Model | Why |
|---|---|---|
| Debaters | **Qwen3-8B** | Reliable tool calling, Apache 2.0; the same model on both sides keeps the debate fair |
| Verifier | **Qwen3-8B** (thinking on) | Needs the most reliable multi-step reasoning |
| Verifier (alternative) | **Gemma 4 E4B** | Smaller and faster; tests whether a smaller verifier is accurate enough |
| Claim extraction | **Qwen3-1.7B** | An easy, high-volume step that doesn't need a large model |
| Judge | **Llama 3.1 8B Instruct** | A different family from the debaters, to limit self-preference bias |
| Reference | One frontier API model, on a small subset | Shows how far our small models are from an upper bound |

**What led to these choices:** they run on our own hardware with no per-token cost, support native tool calling, have permissive licences, and let us use different model families for the debaters and the judge.

*Not chosen:* Phi-4-mini has weaker general knowledge, which matters for debating, so it stays a backup. DeepSeek-R1 distills are slow for multi-turn debates.
