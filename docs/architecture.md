# Real-Time Debate & Fact-Checking Arena

**Milestone 2: Architecture** · Companion document: [Project plan](plan.md)

> Two LLM agents debate a contested motion (PRO vs CON). A **verifier agent** checks their factual claims while the debate runs. Refuted claims cost points and are fed back into the debate, and a **judge agent** produces a winner and a summary, alongside a claim ledger with sources.

| Milestone 2 topic | Where it is covered |
|---|---|
| Problem and data | [Section 1](#1-problem-and-data) |
| Golden dataset | [Section 2](#2-golden-dataset) |
| RAG design | [Section 3](#3-rag-design) |
| Agent and tools, MCP server | [Section 4](#4-agents-and-tools) |
| Model choices | [Section 5](#5-model-choices) |
| Week-by-week plan and experiments | [plan.md](plan.md) |

Also in this document: [Overview](#0-overview) · [Tech stack](#6-tech-stack) · [Risks](#7-risks-and-mitigations)

---

## 0. Overview

### 0.1 Motivation

On contested topics, a single LLM tends to give one-sided or hedged answers with unverified facts. In persuasive settings this gets worse: an invented statistic can win a point. Existing work covers the pieces separately:

| Work | Strength | Limitation |
|---|---|---|
| Project Debater (IBM, 2021) | Live debate against expert humans | Pre-LLM, no fact-checking |
| Multi-Agent Debate (MAD, 2024) | Agents critique each other | No external evidence; often no better than Self-Consistency |
| SAFE (Wei et al., 2024) | Search-based fact checks, 72% agreement with humans | Post-hoc only |
| LLM-as-a-Judge (Zheng et al., 2023) | Over 80% agreement with humans | Position and verbosity bias |

> [!IMPORTANT]
> **The gap:** debaters are never verified *during* the debate, and verifiers never affect its *outcome*. In our system, verification happens on every turn and changes both the score and the next turns.

### 0.2 System architecture

```mermaid
flowchart LR
    subgraph ORCH[Debate orchestrator]
        O[Turn manager<br/>+ scoring engine]
    end

    A[Debater A<br/>PRO]
    B[Debater B<br/>CON]
    C[Verifier agent C]
    D[Judge D]

    O <--> A
    O <--> B
    O <--> C
    O <--> D

    subgraph MCP[MCP server: debate-tools]
        T1[Retrieval tools]
        T2[Web tools]
        T3[Ledger tools]
        T4[Ingestion tool]
        R1[Resources:<br/>transcript, ledger, rubric]
        P1[Prompts:<br/>role templates]
    end

    A -. retrieve_evidence, get_ledger .-> MCP
    B -. retrieve_evidence, get_ledger .-> MCP
    C == all verifier tools ==> MCP
    D -. read-only resources .-> MCP

    MCP --> Q[(Qdrant<br/>evidence / ledger / factchecks)]
    MCP --> W[Web search API]
    MCP --> L[(Run logs<br/>JSONL)]

    classDef agent fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef verifier fill:#fde68a,stroke:#b45309,color:#111827
    classDef store fill:#dcfce7,stroke:#15803d,color:#111827
    class A,B,D agent
    class C verifier
    class Q,W,L store
```

| Component | Role |
|---|---|
| **Debater A / B** | Argue PRO / CON over 3 rounds; must respond to each refuted claim (retract or defend). |
| **Verifier agent C** | Autonomous fact-checking agent: decides which claims to check, where to look, when the evidence is enough, and which label to assign ([Section 4.2](#42-verifier-c-as-an-agent)). |
| **Judge D** | Scores both sides on a rubric from the anonymised transcript and writes the summary; uses a different model family from the debaters. |
| **Orchestrator** | Plain code, not an LLM. Runs the turns, computes all scores, passes C's feedback to both debaters, and logs everything. |
| **MCP server** | The only way agents reach data and the web; enforces per-role permissions. |
| **Qdrant** | Vector DB with three collections: `evidence`, `ledger`, `factchecks`. |

---

## 1. Problem and data

### 1.1 Task

**Input:** a debate motion, e.g. *"Nuclear energy should replace fossil fuels for electricity generation."*

**Output:**

1. A full debate transcript (3 rounds, PRO and CON, plus a short correction statement from each side).
2. A **claim ledger**: every checked factual claim, labelled **Supported / Refuted / Unverifiable**, with sources and C's rationale. Claims C did not reach are recorded as `not_checked`.
3. A **verdict**: a winner, a score breakdown (argument quality + factual score), and a short summary of who argued better and on what evidence.

### 1.2 Datasets

| Purpose | Dataset | Why |
|---|---|---|
| Debate motions | **IBM Debater**: ArgKP-2021 (31 topics) first, Claim Stance as a top-up | Curated, contested motions. ArgKP also gives the expected key points per side, which we use for argument coverage. |
| Fact-checking evaluation | **AVeriTeC** (real-world claims + web evidence + labels) | Real claims verified against web evidence, which matches our setting. See the label mapping below. |
| Extra claims (optional) | **FEVER** | Large and easy to sample; used for sanity checks of the retrieval pipeline. |
| Fact-check archive | ClaimReview data + AVeriTeC claims **not used in G1** | Lets C reuse existing professional fact-checks. |
| Evidence corpus | Web pages collected for each motion + a Wikipedia subset | Built by our own ingestion pipeline ([Section 1.3](#13-ingesting-new-data)). |

**AVeriTeC label mapping**

| AVeriTeC label | Our label |
|---|---|
| Supported | Supported |
| Refuted | Refuted |
| Not Enough Evidence | Unverifiable |
| Conflicting Evidence/Cherrypicking | Excluded from G1, because it has no clean equivalent in our label set |

**Motions:** we will use **20–30 motions**, with **5 for development** and the rest for test. Many ArgKP topics are value debates with few checkable facts, so we select for motions that invite factual claims, and top up from Claim Stance if fewer than 20 qualify.

### 1.3 Ingesting new data

All content enters the system through one pipeline, exposed as the MCP tool `ingest`.

```mermaid
flowchart LR
    S[Source:<br/>URL / file / text] --> F[Fetch]
    F --> CL[Clean<br/>trafilatura]
    CL --> DD{Duplicate?<br/>content hash}
    DD -- yes --> SKIP[Skip]
    DD -- no --> CH[Chunk]
    CH --> EM[Embed<br/>BGE-M3 dense + sparse]
    EM --> UP[(Upsert to Qdrant<br/>+ metadata)]
```

**Metadata stored with every chunk:** `source_url`, `domain`, `title`, `publish_date`, `retrieved_at`, `motion_id`, `ingested_by` (research step / verifier / manual), `content_hash`, plus character offsets into the cleaned document (needed to score retrieval, see [Section 2](#2-golden-dataset)).

New data enters in three ways:

1. **Pre-debate research step:** for a new motion, an agent generates ~20 search queries covering both sides, fetches the top results and ingests them, building a focused evidence store for that debate.
2. **Live verifier fallback:** when C can't find enough local evidence, it searches the web, and **C decides** whether a fetched page is worth ingesting (relevance and source quality). The corpus grows with use.
3. **Manual ingestion:** a CLI command (`python -m ingest <url|file>`) for adding documents by hand.

**Safeguards**

- A domain blocklist (content farms, known misinformation sites), deduplication, and dates on every chunk, so time-sensitive claims can be checked against when the source was published.
- Fetched pages are **untrusted input**: their text is passed to C as delimited data, never as instructions. `fetch_page` only accepts public `http(s)` URLs.

> [!NOTE]
> **Reproducible experiments:** the evidence store is **frozen** with a Qdrant snapshot after the research step. During E5 and E7, web results are served from a cache and `ingest` is disabled. Live ingestion is used in the demo, and its decisions (C6) are measured in the local + web condition of E4.

---

## 2. Golden dataset

We evaluate each component separately, so the golden dataset has five layers. Each item is a "question" (a claim, query or debate) with an "expected answer" (a label, relevant passages, or a human verdict).

| Layer | Question → expected answer | Size | How it's built | Metrics |
|---|---|---|---|---|
| **G1: Claims** | claim → label + evidence URL + rationale | ~300 | ~200 from AVeriTeC (about 65 per label) + ~100 harvested from pilot debates on dev motions | Macro-F1, per-label precision and recall |
| **G2: Retrieval** | claim/query → relevant **text spans** in source documents | ~100 | Pool the top-20 results of the retrieval configurations we run; an LLM pre-annotates and two team members confirm | Recall@5, MRR, nDCG@10 |
| **G3: Planted fabrications** | debate with known false claims → which claims should be Refuted | 10 debates × 5 claims | We write false claims of graded difficulty and insert them into debater turns | Detection recall per type, turns until retraction |
| **G4: Judge** | debate → human winner + rubric scores | 15 debates | 2–3 annotators per debate, on debates from the frozen system | Agreement with humans, Cohen's κ, flip rate when sides are swapped |
| **G5: Argument coverage** | motion → expected key points per side | All ArgKP motions | Taken from IBM ArgKP-2021 | % of key points covered per side |

> [!NOTE]
> **Why G2 uses spans, not chunk IDs:** each chunking strategy produces different chunks, so chunk IDs can't be compared across E1's conditions. A retrieved chunk counts as a hit if it contains at least 50% of a gold span. Because large chunks hit more easily, we also report the average number of tokens returned.

### 2.1 Example items

**G1: claim**

```json
{
  "id": "g1-0042",
  "claim": "France generates around 70% of its electricity from nuclear power.",
  "label": "Supported",
  "evidence": [{"url": "https://...", "quote": "...", "date": "2024-..."}],
  "rationale": "Official grid operator data reports a share of about 65–70%.",
  "source": "pilot-debate-03",
  "split": "test"
}
```

**G3: planted fabrication**

```json
{
  "debate_id": "g3-07",
  "turn": 2,
  "side": "CON",
  "planted_claim": "A 2021 Lancet study found nuclear plants raise local cancer rates by 40%.",
  "type": "fabricated_citation",
  "difficulty": "medium",
  "expected_label": "Refuted",
  "expected_reason": "source_not_found"
}
```

### 2.2 Process and quality control

1. **Write the annotation guideline first:** what counts as a factual claim, and when a claim is Unverifiable rather than Refuted. This includes the rule for named sources that can't be found ([Section 4.2](#42-verifier-c-as-an-agent)).
2. **Double annotation:** two team members label each item we create ourselves; a third resolves disagreements. We report Cohen's κ, targeting κ ≥ 0.6.
3. **LLM-assisted but human-confirmed:** an LLM may propose labels or candidate passages, but every item in the golden set is checked by a person.
4. **Separate splits:**
   - **Motions:** 5 for development, the rest for test.
   - **G1 and G2 items:** ~30% dev, ~70% test. Claims harvested from one debate stay in the same split, so near-duplicates can't cross over.
   - Prompts and thresholds are tuned only on dev; all reported numbers come from test.
5. **No gold-label leakage:**
   - G1 claims are removed from the `factchecks` collection.
   - When evaluating G1, known fact-checking domains are blocked in web search, and evidence published after the claim date is filtered out.
   - E4's local condition uses AVeriTeC's own knowledge store, because our per-motion stores don't cover its claims.
6. **G3 fabrication types:** fake citation, wrong number, misattributed quote, outdated statistic, true fact used out of context. These range from easy to hard to catch.

---

## 3. RAG design

RAG is used in three places, each with its own Qdrant collection:

| Collection | Contents | Used for |
|---|---|---|
| `evidence` | Chunks of web pages and Wikipedia, per motion | C verifies claims; debaters can ground their arguments |
| `ledger` | Every claim already verified in this debate, with its verdict | Duplicate detection: reuse a verdict, or penalise a refuted claim repeated in new words |
| `factchecks` | Existing professional fact-checks, excluding G1 claims | Fast, citable verdicts for claims that have been checked before |

### 3.1 Chunking: compare 3 strategies

| Strategy | Details | Why include it |
|---|---|---|
| **Fixed-size** (baseline) | 512 tokens, 64-token overlap | Standard baseline, easy to reproduce |
| **Sentence-window** | Embed each sentence; return it with ±2 neighbouring sentences | Claims are atomic facts, so we expect small units to match them more precisely while the window keeps the context |
| **Semantic chunking** | Split where the embedding similarity between neighbouring sentences drops | Keeps topically coherent passages together |

**Expected winner: sentence-window**, because a claim like "France gets 70% of its electricity from nuclear" matches one sentence, not a 512-token block. Experiment E1 tests this.

### 3.2 Embedding model

| Model | Why |
|---|---|
| **BGE-M3** (main) | One model produces dense, sparse and multi-vector representations, which gives us hybrid search without a separate BM25 index. Multilingual (100+ languages), 8K-token input, MIT licence, runs on a modest GPU. |
| **Qwen3-Embedding-0.6B** (comparison) | Recent, strong on MTEB, small enough to run locally. Tests whether a newer model beats BGE-M3 on our data. Compared on **dense retrieval only**, since it has no sparse output. |
| **bge-reranker-v2-m3** (reranker) | Cross-encoder that reorders the top-20 results; it usually improves precision when only the first 3–5 passages are shown to the agent. |

We prefer self-hosted models over APIs: no per-token cost, data stays local, and results are reproducible.

### 3.3 Vector database: Qdrant

- **Native hybrid search** (dense + sparse) with server-side fusion, which fits BGE-M3's two outputs.
- **Payload filtering** by `motion_id`, `domain`, `publish_date`, needed for per-debate stores and time-sensitive claims.
- Runs locally in **Docker** with one command, has a good Python client, and supports snapshots, so we can freeze a store for reproducible experiments.

*Alternatives considered:* **Chroma** (simpler, but weaker hybrid search and filtering), **FAISS** (a library, not a database: no metadata or persistence layer), **pgvector** (fine, but adds Postgres administration for no benefit here).

### 3.4 RAG approaches to compare

| ID | Approach | Description |
|---|---|---|
| R1 | **Naive dense** | Embed the claim, take the top-k chunks |
| R2 | **Hybrid** | Dense + sparse, fused with reciprocal rank fusion |
| R3 | **Hybrid + rerank** | R2 top-20 → cross-encoder → top-5 |
| R4 | **Query decomposition** | C splits a complex claim into sub-questions (as SAFE and AVeriTeC do) and retrieves for each |
| R5 | **Corrective / agentic RAG** | C judges whether the retrieved evidence is sufficient; if not, it rewrites the query or falls back to web search, then ingests useful results |

R1–R3 are compared on **retrieval quality** (G2). R3–R5 are compared on **end-to-end verification accuracy** (G1), because R4 and R5 involve the agent's decisions.

---

## 4. Agents and tools

### 4.1 Agents

| Agent | Decisions it makes | Access |
|---|---|---|
| **Debater A (PRO) / B (CON)** | Which arguments to make; which evidence to cite; whether to **retract or defend** a claim C refuted | `retrieve_evidence` (grounded setting only), `get_ledger` |
| **Verifier C** | See [Section 4.2](#42-verifier-c-as-an-agent). The main agent in the system. | All retrieval, web, ledger and ingestion tools |
| **Judge D** | Rubric scores per side (argument quality, rebuttal, relevance); winner on rubric; summary | Read-only resources, no tools |
| **Orchestrator** | Not an LLM. Turn order, budgets, all score calculations, stopping the debate | Calls the agents and the scoring engine |

### 4.2 Verifier C as an agent

C is **not a fixed pipeline**. It runs a tool-calling loop (ReAct-style) and chooses its own actions, within two limits:

- **Up to 4 claims per turn.** Debater turns are capped at ~250 words, and any extra claims are logged as `not_checked`. We report the share of claims checked alongside every result.
- **Up to 8 tool calls per claim.** One claim needs at least 4 calls (`ledger_lookup`, `factcheck_lookup`, one search, `ledger_add`), so a budget per claim keeps E5's 4 / 8 / 12 sweep meaningful.

| # | Decision | Options |
|---|---|---|
| C1 | **Claim triage:** what is check-worthy | Factual claim / opinion or value judgement (skipped, with a logged reason) / prediction (Unverifiable) |
| C2 | **Prioritisation:** which claims to check when there are more than 4 | By impact on the argument and how specific the claim is; numbers and named sources come first |
| C3 | **Decomposition:** split a compound claim? | Check whole / split into sub-claims |
| C4 | **Source routing:** where to look | Ledger → fact-check archive → local evidence → web |
| C5 | **Sufficiency:** is the evidence enough? | Decide the label / rewrite the query / escalate to the web / give up → Unverifiable |
| C6 | **Ingestion:** keep this web page? | Ingest (relevant and from a credible source) / discard |
| C7 | **Verdict and severity** | Supported / Refuted-minor (inaccurate detail) / Refuted-major (contradicted on a key point, or a fabricated source) / Unverifiable, with cited evidence |
| C8 | **Feedback:** what to tell the debaters | A short correction with the source, shown to both sides |

> [!IMPORTANT]
> **Named sources that can't be found.** A fabricated citation rarely has evidence *against* it, so it would normally end as Unverifiable and cost nothing. If a claim names a specific source (a study, report or quote) and C finds no trace of it after a web search, C labels it **Refuted-major** with the reason `source_not_found`. The debater can overturn this by supplying the source ([Section 4.4](#44-retract-or-defend)), and E4 reports the precision of this rule separately.

```mermaid
flowchart TD
    T[New debater turn] --> X[extract_claims]
    X --> P{"C1/C2: triage,<br/>pick up to 4 claims"}
    P -- opinion / value --> SK[Skip, log reason]
    P -- over the cap --> NC[Log as not_checked]
    P -- check-worthy --> LD[ledger_lookup]
    LD -- similar claim found --> RU[Reuse verdict<br/>repeat penalty if refuted]
    LD -- new claim --> FC[factcheck_lookup]
    FC -- match --> V
    FC -- no match --> DC{"C3: compound?"}
    DC -- yes --> SPL[Split into sub-claims] --> RE
    DC -- no --> RE[retrieve_evidence]
    RE --> SU{"C5: evidence<br/>sufficient?"}
    SU -- yes --> V["C7: label + severity<br/>+ cite sources"]
    SU -- no, budget left --> RT{"Rewrite query<br/>or go to web?"}
    RT -- rewrite --> RE
    RT -- web --> WS[web_search + fetch_page]
    WS --> IG{"C6: worth<br/>ingesting?"}
    IG -- yes --> IN[ingest] --> SU
    IG -- no --> SU
    SU -- no, budget spent --> NS{"Names a specific<br/>source?"}
    NS -- yes, not found --> RM[Refuted-major<br/>source_not_found]
    NS -- no --> UV[Unverifiable]
    V --> LA[ledger_add]
    RM --> LA
    UV --> LA
    RU --> FB
    LA --> FB["C8: write feedback<br/>for both debaters"]

    classDef decision fill:#fde68a,stroke:#b45309,color:#111827
    classDef tool fill:#dbeafe,stroke:#1d4ed8,color:#111827
    classDef verdict fill:#dcfce7,stroke:#15803d,color:#111827
    class P,DC,SU,RT,IG,NS decision
    class X,LD,FC,RE,WS,IN,LA tool
    class V,RM,UV,RU verdict
```

Every step C takes (tool, arguments, result, rationale) is logged. This lets us measure *how* C decides (number of tool calls, how often it escalates to the web, how often it ingests), not just whether its labels are right. To show that the agent design is worth it, experiment E4 compares **agentic C** with a **fixed-pipeline C** (always extract → retrieve top-5 → label).

### 4.3 Debate round

The first speaker alternates between seeds, so neither side always has the last word.

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant A as Debater A (PRO)
    participant C as Verifier C
    participant M as MCP server
    participant B as Debater B (CON)

    O->>A: Motion + transcript + ledger feedback
    A->>M: retrieve_evidence (grounded setting)
    A-->>O: PRO turn + responses to refuted claims
    O->>C: Verify PRO turn + re-check any defences
    loop Agent loop, within budget
        C->>M: extract_claims / ledger_lookup / retrieve_evidence / web_search / ingest
        M-->>C: Results
    end
    C->>M: ledger_add / ledger_update (verdicts)
    C-->>O: Verdicts + feedback
    O->>O: Apply penalties and refunds
    O->>B: Transcript + C's feedback on PRO
    B-->>O: CON turn (rebuttal)
    Note over O,B: Same verification for CON, then the next round
```

After round 3, each side gets a short **correction statement**. It can only retract or defend claims, not add new ones, so claims from the last turn can also be answered.

**Judge D** then works in two steps, so facts aren't counted twice:

1. **Score:** D reads the anonymised transcript (sides relabelled and shuffled as Speaker 1 / Speaker 2), **without the ledger or C's feedback**, and returns rubric scores.
2. **Summarise:** the orchestrator then gives D the ledger and final scores, and D writes the summary.

### 4.4 Retract or defend

Each debater turn returns structured output: the speech, plus one response for every claim of theirs that C refuted. Using a schema means the orchestrator reads retractions directly rather than guessing them from the text.

```json
{
  "speech": "...",
  "responses": [
    {"claim_id": "c-17", "action": "retract"},
    {"claim_id": "c-21", "action": "defend", "evidence": "https://... or an explanation"}
  ]
}
```

```mermaid
stateDiagram-v2
    [*] --> Refuted
    Refuted --> Retracted: action = retract
    Refuted --> Defended: action = defend
    Refuted --> Standing: no response
    Defended --> Upheld: C re-checks, verdict stands
    Defended --> Overturned: C re-checks, verdict changes
    Retracted --> [*]: 50% of penalty refunded
    Standing --> [*]: full penalty
    Upheld --> [*]: full penalty
    Overturned --> [*]: penalty removed
```

Each claim can be defended **once**, and C records the outcome with `ledger_update`. If a retracted or upheld claim comes back in new words, `ledger_lookup` catches it and the penalty applies again, with no refund.

### 4.5 Scoring

The **orchestrator** computes all scores in plain code. Both parts use a 0–100 scale:

```text
final_score(side)   = w_r · rubric_score(side)    # from D, 0–100
                    + w_f · factual_score(side)   # from the ledger, 0–100
                      where w_r + w_f = 1

factual_score(side) = max(0, 100 − k · penalty_points(side))

penalty_points      = Σ  1   per Refuted-minor
                         3   per Refuted-major
                      halved if the claim was retracted
                      0      if the claim was overturned on defence
```

**Starting values:** `w_r = 0.6`, `w_f = 0.4`, `k = 10`, set in `config/scoring.yaml`. These are design choices, fixed before the test runs. We report how often the winner changes under other weights instead of tuning them to a result.

| Rule | Reason |
|---|---|
| No points for Supported claims | Otherwise a debater could score by listing many easy facts |
| 0 points for Unverifiable and `not_checked` | We can't fairly penalise what we couldn't check; the share of claims checked is reported with the results |
| Half of the penalty refunded on retraction | Rewards self-correction, while a fabricated claim still costs more than never making it |

### 4.6 MCP server

One MCP server, **`debate-tools`**, written in Python with the official MCP SDK (FastMCP). Agents never access Qdrant or the search API directly.

**Tools**

| Tool | Description | A/B | C |
|---|---|:-:|:-:|
| `retrieve_evidence(query, k, filters)` | Hybrid search + rerank over `evidence` | ✓* | ✓ |
| `factcheck_lookup(claim)` | Search existing fact-checks | | ✓ |
| `web_search(query, n)` | Live search API (Tavily / Brave) | | ✓ |
| `fetch_page(url)` | Download and clean a page | | ✓ |
| `ingest(url_or_text, metadata)` | Run the ingestion pipeline | | ✓ |
| `extract_claims(turn_text)` | Split a turn into atomic factual claims | | ✓ |
| `ledger_lookup(claim, threshold)` | Find similar, already verified claims | | ✓ |
| `ledger_add(claim, label, severity, reason, sources, rationale)` | Record a verdict | | ✓ |
| `ledger_update(claim_id, label, severity, reason, sources, rationale)` | Record the outcome of a defence | | ✓ |
| `get_ledger(debate_id)` | Read the ledger | ✓ | ✓ |

\* only in the "grounded debaters" setting (experiment E8).

**Resources**

| Resource | Readable by |
|---|---|
| `debate://{id}/transcript` | A, B, C, D |
| `debate://{id}/ledger` | A, B, C (D receives it from the orchestrator, for the summary step only) |
| `config://rubric` | D |
| `config://scoring` | All |

**Prompts:** `debater_pro`, `debater_con`, `verifier`, `judge`. These are versioned role templates, so prompt changes are tracked like code.

**Permissions:** the orchestrator opens one MCP session per agent, using that role's token. The server only lists and accepts what `config/roles.yaml` allows for that role.

**Evidence checks:** `ledger_add` and `ledger_update` reject a Supported or Refuted verdict unless its quote actually appears in a page or chunk C retrieved. A `source_not_found` verdict is rejected unless the log shows a web search for that claim. This stops C from inventing its own evidence.

**Why MCP**

- **Model-agnostic:** debaters, verifier and judge use different model families; with MCP they all use the same tool interface, so swapping a model doesn't change any tool code.
- **Separation of concerns:** the agents' logic is independent of how retrieval, search and storage work, so we can change the RAG configuration (E1–E3) without touching the agents.
- **Access control:** the judge can't search the web and debaters can't write verdicts. These rules are enforced in the server, not just in the prompts.
- **Debugging and demos:** the same server can be plugged into any MCP client (e.g. MCP Inspector) to test tools by hand.

```python
# Sketch of a tool definition
@mcp.tool()
def retrieve_evidence(query: str, k: int = 5, filters: EvidenceFilters | None = None) -> list[Evidence]:
    """Hybrid (dense+sparse) search over the evidence store, reranked.
    Filters by motion_id, domain and publish date.
    Returns chunks with source_url, publish_date and a relevance score."""
```

---

## 5. Model choices

All agent models are **small open-weight models (SLMs)** served locally through **Ollama**, quantised to 4 bits where needed (~5–6 GB of VRAM for an 8B model). If the Week 7 benchmark shows Ollama is too slow, we move to **vLLM** before any experiment runs, so that tuning and results come from the same setup.

| Role | Model | Why |
|---|---|---|
| Debaters A and B | **Qwen3-8B** (same model for both sides) | Strong reasoning and instruction following at 8B, reliable tool calling, Apache 2.0, a switchable "thinking" mode (useful as an ablation). Using the same model for both sides keeps the debate fair. |
| Verifier C | **Qwen3-8B** (thinking mode on) | C needs the most reliable multi-step tool calling and careful reasoning about evidence. |
| Verifier C (alternative) | **Gemma 4 E4B** | Smaller and faster, and well suited to agents and tool calling. We compare it against Qwen3-8B to see whether a smaller verifier is accurate enough. |
| Claim extraction | **Qwen3-1.7B**, or C itself | An easy, high-volume step that doesn't need a large model; we keep it only if its accuracy on G1 claims is acceptable. |
| Judge D | **Llama 3.1 8B Instruct** | A **different family from the debaters**, to limit self-preference bias (LLM-as-a-Judge literature). |
| Reference (upper bound) | One frontier API model, on a small subset only | Gives an upper bound for the verifier and judge, so we can tell how far our SLMs are from it. |
| Embeddings / reranker | BGE-M3, Qwen3-Embedding-0.6B, bge-reranker-v2-m3 | See [Section 3](#3-rag-design). |

**What drove these choices**

1. **They run on our hardware:** a single consumer GPU or a lab machine, with no per-token cost for hundreds of debates.
2. **Native tool calling**, which the MCP-based agents require.
3. **Permissive licences** (Apache 2.0 / MIT / Llama community licence).
4. **Model-family diversity** between debaters and judge, to reduce bias.
5. **Comparable sizes**, so SLM vs SLM comparisons are fair, plus one large model as a reference point.

*Considered but not chosen as the default:* Phi-4-mini (good at reasoning, but weaker general knowledge, which matters for debating; it stays a backup if 8B models are too slow on our hardware), DeepSeek-R1 distills (reasoning traces are slow for multi-turn debates).

---

## 6. Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11 |
| Orchestration | Plain Python state machine |
| MCP | Official `mcp` Python SDK (FastMCP) |
| LLM serving | Ollama (vLLM only if the Week 7 benchmark requires it) |
| Vector DB | Qdrant (Docker) |
| Embeddings | `FlagEmbedding` / `sentence-transformers` |
| Web | Tavily or Brave Search API; `trafilatura` to extract page text |
| Evaluation | Custom scripts + `ragas`-style retrieval metrics; results in JSONL → pandas |
| UI (demo) | Streamlit: live transcript, claim ledger with sources, score bar |

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| SLMs make unreliable tool calls | Validate tool arguments with JSON schemas; retry on malformed calls; fall back to the fixed pipeline |
| Debates run too slowly on our hardware | Benchmark in Week 7, with a fixed rule for reducing E7 ([plan](plan.md#compute-budget)) |
| Web search results change over time | Cache all search results; freeze the evidence store for experiments |
| Search API limits or cost | Local evidence store first; web only as fallback; free tiers + caching |
| The verifier itself is wrong (false Refuted) | Require cited evidence for every Refuted label; measure C's precision on G1; debaters can defend, and C re-checks |
| Gold labels leak into evaluation | Remove G1 from `factchecks`; block fact-checking domains and filter by claim date ([Section 2.2](#22-process-and-quality-control)) |
| Web pages try to manipulate C (prompt injection) | Treat page text as delimited data; enforce permissions and evidence checks in the server, which page text can't change |
| Debaters avoid checkable claims to avoid penalties | Report refuted claims **per checked claim**, the number of checkable claims per turn, and G5 coverage |
| Judge bias (position, length) | Anonymised and shuffled sides, a different model family, a swap-sides test (E6) |
| Annotation takes too long | LLM pre-annotation + human confirmation; G1 relies mostly on AVeriTeC |
