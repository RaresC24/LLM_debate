# Real-Time Debate & Fact-Checking Arena

Two LLM debaters argue a contested motion: A argues PRO and B argues CON, over three rounds and
closing statements. After every turn the verifier pulls out the factual claims and checks each
one. It tries the cheapest source first: the claim ledger, then published fact checks, then our
evidence store, then live web search. It labels each claim Supported, Refuted-minor,
Refuted-major or Unverifiable. A refuted claim costs penalty points, and both debaters see its
correction. The judge scores the anonymised transcript. The final score is 0.6 × the judge's
rubric score + 0.4 × the factual score. The agents call their tools on the `debate-tools` MCP
server, and the models run locally in Ollama or LM Studio.

## Prerequisites

- [uv](https://docs.astral.sh/uv/), which installs Python 3.11 itself
- Docker, to run Qdrant locally
- [Ollama](https://ollama.com/) or [LM Studio](https://lmstudio.ai/) for the models
- [Node.js](https://nodejs.org/), only for the Brave search provider: its MCP server runs
  locally through `npx`
- GNU Make, optional: every target is one plain command (see Commands). On Windows:
  `winget install ezwinports.make` or `choco install make`.

## Getting started

```bash
make sync                    # install dependencies, dev tools included
cp .env_template.txt .env    # then fill in .env
make qdrant-up               # start Qdrant on localhost:6333
make migrate                 # create the SQLite tables
make health                  # check the database, Qdrant and the model server answer
```

## Commands

`make help` lists the targets. Each one runs a single command, which works without make too,
in PowerShell or bash.

| Make | Command | What it does |
|---|---|---|
| `make sync` | `uv sync` | install dependencies, dev tools included |
| `make format` | `uv run ruff check --select I --fix` then `uv run ruff format` | sort imports and format the code |
| `make format-check` | `uv run ruff format --check` | check formatting without changing files |
| `make lint` / `make lint-fix` | `uv run ruff check` / `uv run ruff check --fix` | lint |
| `make typecheck` | `uv run pyright` | typecheck |
| `make test` | `uv run pytest` | unit tests: no network, model server, database or Qdrant |
| `make check` | the four checks above | what CI runs |
| `make qdrant-up` / `make qdrant-down` | `docker compose -f dev/docker-compose.yaml up -d --wait` / `... down` | start or stop Qdrant; its data volume is kept |
| `make migrate` | `uv run alembic upgrade head` | apply every pending migration |
| `make downgrade-one` / `make downgrade-all` | `uv run alembic downgrade -1` / `... base` | undo the last migration or every one |
| `make health` | `uv run python -m arena.main health` | check that the database, Qdrant and the model server answer, and list its models |
| `make mcp-server ROLE=verifier` | `uv run python -m arena.main mcp-server --role verifier` | serve the `debate-tools` MCP server over stdio, to a client with that role |
| | `uv run python -m arena.rag --help` | ingest, search, and evaluate evidence in Qdrant |
| `make telemetry-report` | `uv run python -m arena.main telemetry-report` | sum the traces into latency, error, token and cost tables; `--json` for JSON |
| `make mcp-server-http` | `uv run python -m arena.main mcp-server --transport http` | serve it over HTTP at `http://127.0.0.1:8000/mcp`; `--host` and `--port` change where |
| | `uv run python -m arena.verifier --help` | extract and check claims with verifier C |
| `make debate` | `uv run python -m arena.main debate` | run one debate and print it; see Debates |
| `make demo` | `uv run streamlit run app/demo.py` | open the demo page: a live debate, or a replay |
| `make compare-memory` | `uv run python -m arena.main compare-memory` | compare the two memories of the debaters; see Debates |
| | `uv run --extra rag python -m arena.main e7 --help` | the main experiment: `prepare`, `run` and `report`; see [Running the experiments](docs/run-experiments.md) |
| `make research MOTION="..."` | `uv run python -m arena.main research --motion "..."` | research a motion before a debate: write PRO and CON evidence to `data/research/<motion-slug>.jsonl` |
| `make load-motions` | `uv run python -m arena.main load-motions` | write the motions to `data/motions.jsonl` and golden set G5 to `data/golden/g5_coverage.jsonl`, from the datasets in `data/raw/` |
| `make harvest-fact-checks QUERY="..."` | `uv run python -m arena.main harvest-fact-checks --query "..."` | merge the published fact checks the Google Fact Check Tools API finds into `data/factchecks.jsonl` |
| `make measure-research-coverage` | `uv run --extra rag python -m arena.main measure-research-coverage` | measure how many key points of golden set G5 the ingested research covers, and write each key point's result to `data/research/research_coverage.jsonl` |

`uv run python -m arena.main --help` lists the app's own commands.

Before pushing, run `make format`, then `make check`. CI runs the same checks.

`research` takes `--search-provider <name>` (repeat it for several; default
`WEB__SEARCH_PROVIDER_NAMES`) and `--output-file <path>`. It is a real run: the model in
`LLM__RESEARCH_MODEL_NAME` writes three search queries per side, then the pages they find are
searched and fetched (through the web cache, so `WEB__IS_FROZEN=true` repeats a run offline).
Each line of the file is one page: the motion id, the sides whose queries found it, the query,
the provider, the URL, title, text, publication date and fetch time. Pages are kept once per URL
and once per text; a search or page that fails is logged and skipped, and a run that reads no
page fails with 19006 and keeps the motion's older file. `data/research/` holds the full text of
scraped pages, so it is gitignored.

`load-motions` reads two IBM Debater datasets you download yourself (both are listed on
https://research.ibm.com/haifa/dept/vst/debating_data.shtml, under CC-BY-SA; IBM now gives
access on request); `data/raw/` is gitignored:

- **ArgKP-2021**, the Key Point Analysis 2021 shared task's data (31 topics with expert key
  points). Its GitHub repository (`IBM/KPA_2021_shared_task`) is offline; Software Heritage
  keeps the release (https://archive.softwareheritage.org, search `KPA_2021_shared_task`).
  Put its `kpm_data/` and `test_data/` folders in `data/raw/argkp/` (`--argkp-directory` names
  another folder); `load-motions` reads every `key_points_*.csv` in them, each with the columns
  `key_point_id`, `key_point`, `topic` and `stance` (`1` pro, `-1` con).
- **Claim Stance** (55 topics with claims), from
  https://huggingface.co/datasets/ibm-research/claim_stance: put its `train.csv` and `test.csv`
  in `data/raw/claim_stance/` (`--claim-stance-files` names other files). Each needs the
  column `topicText`.

Each topic becomes a motion (a topic in both datasets is kept once, as ArgKP's). Five motions,
drawn with a fixed seed, form the dev split for tuning and the rest the test split, so the same
files always give the same split. Each line of `data/motions.jsonl` is one motion: its id, text,
dataset and split. Each line of `data/golden/g5_coverage.jsonl` is one ArgKP motion with its key
points and their sides, which research should find evidence for. Both files are committed and
are rewritten whole on each run. A missing file, a missing column or an unreadable row fails
with 20000, naming the file and the line or columns.

`harvest-fact-checks` takes `--query <text>` or `--source-url <url>`, each repeatable; a run
takes one kind. A query asks the Google Fact Check Tools API (needs `WEB__FACT_CHECK_API_KEY`)
for English fact checks, up to 200 claims; a source URL is a fact-check page whose
`ClaimReview` markup is read, with the checks of a page fetch (robots.txt, public addresses,
the fact-check blocklist when it is on) and no cache, so frozen mode refuses it. Each line of
`data/factchecks.jsonl` is one fact check: the review URL, the claim, the claimant and claim
date, the publisher's textual rating, the publisher, the review date and its language. Fact
checks are merged by review URL and claim, so a harvest only adds or refreshes lines. The file
is committed: it holds short claims and verdicts, not page text. A page that can't be read is
logged and skipped; a failed API search fails the run and leaves the file as it was.

`measure-research-coverage` is golden set G5's metric: the share of a motion's key points
that its research evidence covers. It reads what the evidence store holds, so ingest a
motion's research file first, with the RAG's own command (see `docs/rag.md` for its
setup):

```powershell
uv run --extra rag python -m arena.rag ingest jsonl data/research/<motion-slug>.jsonl
make measure-research-coverage
```

For each motion of `data/golden/g5_coverage.jsonl`, each key point is searched in the
motion's evidence the way the verifier searches (`VERIFIER__RETRIEVAL_METHOD`, five
passages), and the model in `LLM__RESEARCH_MODEL_NAME` answers whether a passage gives a
fact, figure, study or example a debater could cite for it. A key point with no passage is
not covered. A motion with no evidence in the store is skipped, and a run where every motion
is skipped fails with 19010. The log has the coverage of each motion and the totals per
side; each line of `data/research/research_coverage.jsonl` is one key point: its motion, id,
text and side, whether it is covered, and the URLs of the passages the model read. The first
search downloads the RAG's models from Hugging Face; set `HF_HOME` to choose their folder.

An MCP client starts the server with the command
`uv run --directory <path to this repository> python -m arena.main mcp-server --role verifier`
(or `debater`, `judge`). Logs go to
stderr, because the protocol uses stdout. To let several clients share one server (the
debaters, the verifier and the judge), run `make mcp-server-http` and connect them to
`http://127.0.0.1:8000/mcp`, each sending its role in the `X-Debate-Role` header.

## Debate tools

The agents reach evidence and the web only through these tools. The evidence search,
fact-check and ingest tools run on the RAG (`src/arena/rag`), and `ingest` downloads
pages with its fetcher; `web_search` and `fetch_page` run on web research
(`src/arena/web`).

| Tool | What it does |
|---|---|
| `check_health` | check that the database and Qdrant answer |
| `retrieve_evidence` | search the evidence corpus, by motion or domain |
| `factcheck_lookup` | find published fact checks of close claims |
| `web_search` | search the web for pages to read |
| `fetch_page` | read the main text of a web page or PDF, marked as untrusted |
| `ingest` | download a page into a motion's evidence |
| `ledger_lookup` | find a claim already checked in this debate |
| `ledger_add` | record the first verdict on a claim |
| `ledger_update` | change a recorded claim's verdict or status |
| `get_ledger` | read every checked claim of a debate, optionally with its history |

`web_search` takes a `query` of 1–400 characters and a `limit` of 1–10 results (default 5),
and returns leads (title, address, snippet), best first, from the providers in
`WEB__SEARCH_PROVIDER_NAMES`. The verifier reads them with `fetch_page` before it quotes
them, since only pages read through `fetch_page` can be quoted in a verdict. `fetch_page`
reads an HTML page or a PDF from a public address that the site's robots.txt allows, and
returns at most 12,000 characters of its main text, with `is_text_truncated` set when the
page holds more. Both answer from the web cache first. `extract_claims` comes with the claim extractor
(P4).

### Claim ledger

The ledger is the debate's memory of checked claims, in the SQLite database (`make migrate`
creates its tables). Each entry holds the claim, the side that made it, the current verdict
(label, quotes, page addresses, rationale, confidence) and a status: `checked`, then
`retracted` by the debater, or `overturned` or `upheld` after a defence is rechecked.

- **History:** every write adds a row to `ledger_revisions`, and the database refuses to
  change those rows, so earlier verdicts are never lost. `get_ledger` with
  `with_history` returns them.
- **Retries:** every write carries an idempotency key. Sending the same write again with
  the same key returns the entry without writing twice; using the key for a different
  write is an error.
- **Lookup:** `ledger_lookup` matches the same words, or claims sharing at least 60% of
  their content words, within one debate.

### Resources and prompts

Besides tools, the server offers documents an agent reads (MCP resources) and versioned
role prompts. The debate transcript comes from the orchestrator; until P5's is merged a
fake in `src/arena/services/transcript.py` serves one debate, `demo-debate`.

| Resource | What it holds | Who may read it |
|---|---|---|
| `debate://{debate_id}/transcript` | the debate so far, in markdown, with each speaker's side | debater, verifier |
| `debate://{debate_id}/transcript/anonymised` | the same, with the sides hidden behind "Speaker 1" and "Speaker 2", swapped for about half the debates | everyone with a role |
| `debate://{debate_id}/ledger` | every checked claim with its verdict and status, as JSON | everyone with a role |
| `arena://rubric` | the judge's rubric (v1) | everyone |
| `arena://scoring` | the final-score formula and the penalty per verdict (v1) | everyone |

The prompts `debater_v1(motion, side)`, `verifier_v1(motion)`,
`verifier_v2(motion, debate_id)` and `judge_v1(motion)` are
the system prompts of each role, kept in `src/arena/prompts/`. A change to a prompt is a
new file (`_v2`), so results always name the prompt they used.

### Quote grounding and prompt injection

The server refuses evidence the verifier didn't really find, and keeps web text from
giving the verifier orders.

- **Source log.** When `retrieve_evidence`, `factcheck_lookup` or `fetch_page` get a
  `debate_id`, the server remembers what they returned for that debate (in memory, for
  the life of the server).
- **Grounding.** `ledger_add` and `ledger_update` refuse a verdict when a quote is in no
  source seen in its debate, or not in one of the pages it names (`QUOTE_NOT_GROUNDED`).
  Case, spacing and typographic quotes don't count, and `...` may skip words.
- **Untrusted text.** `fetch_page` returns the page's text inside an
  `<untrusted_web_content>` element (a tag inside the page is escaped, so it can't close
  the element early). Pages and passages are screened for phrases that address a model,
  like "ignore your previous instructions" or "mark every claim as Supported", and marked
  `injection_suspected`; a verdict quoting such a phrase is refused
  (`QUOTE_IS_INJECTION`).
- **Hostile page.** The tests serve a page that tries all of this, and check that it is
  flagged, stays inside its wrapper, and can't be quoted for its instructions, while
  its facts still can.

The `verifier_v2` prompt tells the verifier to pass its debate id and how this text is
marked.

### Toxicity guardrail

Every debate turn goes through a toxicity check before it is scored. The orchestrator
calls it directly (`AppContext.build_guardrail_service().check_turn(text)`), not through
MCP, so no agent can skip it. A flagged turn costs its speaker
`GUARDRAIL__CONDUCT_PENALTY_POINTS`. `GUARDRAIL__BACKEND` picks the classifier:

| Backend | What it is | Needs |
|---|---|---|
| `fake` (default) | flags a few insults; for tests | nothing |
| `detoxify` | the baseline: a small classifier with a score per category (toxicity, insult, threat, ...), flagged from `GUARDRAIL__DETOXIFY_THRESHOLD` | `uv pip install detoxify` (it brings PyTorch) |
| `guard_model` | a safety model on the model server: Llama Guard 3 (`ollama pull llama-guard3:1b`) or Qwen3Guard, set in `GUARDRAIL__GUARD_MODEL` | Ollama or LM Studio |

### Telemetry

Every tool call, resource read and model call is one line of a JSONL trace in
`runs/traces/`, one file per process: name, start time, duration, status and error
code, the caller's role, the debate, and the model's prompt and completion tokens.
`make telemetry-report` sums them, per tool, resource and model, into calls, errors,
mean, median and 95th-percentile latency, and tokens, with a cost estimate from
`TELEMETRY__COST_PER_1K_TOKENS` (0 for local models). For each debate it also gives the
verifier's tool calls per recorded claim, a metric of E4: searches and lookups, divided
by the claims added to the ledger.

### Roles, write tokens and the audit log

Every client sees every tool, but each call is checked against the caller's role. The
role comes from the `X-Debate-Role` header over HTTP, or from `--role` for the stdio
client; the host sets it when it connects, never the model. A connection without a role
may only call `check_health`.

| Role | Tools |
|---|---|
| `debater` | `check_health`, `get_ledger`; also `retrieve_evidence` when `POLICY__GROUNDED_DEBATERS=true` (E8) |
| `verifier` | every tool |
| `judge` | `check_health`, `get_ledger` |

**Write tokens.** `ledger_add`, `ledger_update` and `ingest` also need a `write_token`: an
HMAC the orchestrator signs, with `POLICY__WRITE_TOKEN_SECRET`, for exactly one write
(the tool plus the debate and claim, or the motion and page). A model never sees the
secret, so it can't forge a token, even when a web page tells it to. Tokens expire after
`POLICY__WRITE_TOKEN_TTL_SECONDS`. In code, the orchestrator calls
`WriteTokenService.mint(tool, scope)`. Without a
secret, every write is refused.

**Audit log.** Every write, allowed or failed, and every refused call is appended to the
`audit_log` table with the caller's role, the tool, what it targeted and its arguments
(never the token). The database refuses to change or delete a line.

The [Part 2 RAG guide](docs/rag.md) covers model setup, ingestion, retrieval,
and G2 evaluation.

## Debate tools and verifier training

Run the claim extractor, Judge D, and the verifier tools from the repository root. See
[the Part 6 guide](docs/part6.md) for commands, fixtures, and the optional GPU workflow.

## Debates

`uv run python -m arena.main debate "<motion>" --rounds 3` runs a debate between two
players on the model server. The code is in `src/arena/debate/`. `host.py` runs these steps
and saves after each one:

```text
answer -> speak -> check -> remember -> answer -> speak -> ... -> answer -> judge
```

- **answer:** the next player retracts or defends, once, each of its refuted claims
- **speak:** it gives a speech, knowing the summary, the last speech and the refuted claims
- **check:** the fact-checker and the insult check read the speech
- **remember:** the summary is updated
- **judge:** the judge scores the arguments and `scoring.py` computes the winner

The same command continues a debate that stopped, or shows a finished one again. `--new`
starts it over. `connections.py` plugs in the real parts:

- **Fact-checker (P4):** verifier C with the `debate-tools` server. Without Qdrant and evidence
  the debate still runs, but most claims end as Unverifiable.
- **Insult check (P3):** the guardrail in `GUARDRAIL__BACKEND`. Its default is only a word list.
- **Judge (P6):** scores the speeches without seeing the fact-checks. A badly formed answer is
  asked for again, up to 3 times. When the scores are fixed, it reads the refuted claims and
  sums up the debate.

With `--fake` the verdicts and scores are made up, only to try the program without evidence.

The players read a short **summary** of the debate and the opponent's last speech. With
`--memory trimming` they read only the last 2 speeches, word for word. To compare the two:

```bash
uv run python -m arena.main compare-memory
```

It gives both memories the same 8 speeches, which have 16 known points, and prints how
many points the next player can still see, how many words it reads and the time spent. Every
measurement is saved in `runs/memory-comparison.jsonl`. It shows what is remembered, not which
memory makes a player debate better.

### E7, the main experiment

`e7 prepare` collects evidence for the test motions, `e7 run` holds the debates and `e7 report`
shows the numbers. For every motion and seed there is a debate without the fact-checker, whose
speeches are checked afterwards, and one with it. Everything is saved in `runs/e7`, and the same
command continues a run that stopped. [Running the experiments](docs/run-experiments.md)
explains the setup, the commands and the table.

## Configuration

Settings come from the environment and from `.env`. Variables set in the environment take
priority. Groups nest with `__`.

| Variable | Default | Description |
|---|---|---|
| `ENVIRONMENT` | `local` | `local` logs readable text; `test`, `dev` and `prod` log JSON lines |
| `APP__NAME` | `debate-arena` | App name in the logs and the health check |
| `APP__VERSION` | `0.1.0` | App version in the health check |
| `LOGGING__LEVEL` | `INFO` | Minimum log level: `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `DATABASE__CONNECTION_STRING` | `sqlite+aiosqlite:///arena.sqlite3` | SQLAlchemy URL of the SQLite database, relative to the working folder |
| `VECTOR_STORE__URL` | `http://localhost:6333` | Qdrant REST URL |
| `VECTOR_STORE__API_KEY` | unset | Qdrant API key; unset for a local server |
| `LLM__BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible API of the model server: Ollama at `:11434/v1`, LM Studio at `:1234/v1` |
| `LLM__API_KEY` | unset | API key of the model server; unset for local ones |
| `LLM__TIMEOUT_SECONDS` | `300` | Timeout of one model call |
| `LLM__RESEARCH_MODEL_NAME` | `qwen3:8b` | Model that writes the research step's PRO and CON search queries, as the model server names it (Ollama `qwen3:8b`; LM Studio uses its own names) |
| `VERIFIER__MODEL` | `qwen3:8b` | Model verifier C asks |
| `VERIFIER__THINK` | `false` | Let the verifier's model reason before it answers (slower, Qwen3 only) |
| `VERIFIER__MAX_TOOL_CALLS` | `8` | Tool calls the verifier may make per claim |
| `VERIFIER__SAMPLES` | `3` | Verdict samples the verifier votes on; `1` turns the vote off |
| `VERIFIER__RETRIEVAL_METHOD` | `r3` | P2's retriever behind `retrieve_evidence`: `r1`, `r2`, `r3`, `r6`, `r7` or `bm25` |
| `HTTP_CLIENT__TIMEOUT_SECONDS` | `30` | Default timeout of outbound requests |
| `WEB__SEARCH_PROVIDER_NAMES` | `["duckduckgo"]` | Search providers asked when the caller names none, as a JSON list: `duckduckgo`, `wikipedia`, `tavily`, `exa`, `brave`. A provider that needs a key must have one, or startup fails |
| `WEB__SEARCH_PROVIDERS__<NAME>__API_KEY` | unset | API key of `TAVILY`, `EXA` or `BRAVE`, which are searched through their MCP servers (Tavily's and Exa's hosted ones, Brave's started with `npx`). A provider without a key can't be asked; the free ones take no key |
| `WEB__FACT_CHECK_API_KEY` | unset | API key of the Google Fact Check Tools API, which `harvest-fact-checks --query` searches; without it, the command reads only fact-check pages |
| `WEB__IS_FACT_CHECK_BLOCKLIST_ENABLED` | `false` | Leave fact-check sites out of searches and page fetches, for evaluations on fact-checked claims |
| `WEB__IS_FROZEN` | `false` | Answer searches and page fetches only from the web cache in the database, so an experiment repeats exactly; what the cache lacks fails with 19005. A copy of the SQLite file keeps a run's cache |
| `DEBATE__MODEL_NAME` | `qwen3.5-4b` | Model of the debaters, as the model server names it |
| `DEBATE__JUDGE_MODEL_NAME` | unset | Model of the judge; unset uses `JUDGE_MODEL` from the environment, then `qwen3.5-4b` |
| `DEBATE__SAVE_FILE` | `runs/debates.sqlite` | SQLite file of the saved debates |
| `POLICY__WRITE_TOKEN_SECRET` | unset | Secret the orchestrator and the server sign write tokens with; unset refuses every write |
| `POLICY__WRITE_TOKEN_TTL_SECONDS` | `600` | How long a write token stays valid |
| `POLICY__GROUNDED_DEBATERS` | `false` | Let debaters call `retrieve_evidence` (E8) |
| `GUARDRAIL__BACKEND` | `fake` | Toxicity classifier: `fake`, `detoxify` or `guard_model` |
| `GUARDRAIL__GUARD_MODEL` | `llama-guard3:1b` | Model name for `guard_model`: Llama Guard 3 or Qwen3Guard |
| `GUARDRAIL__DETOXIFY_THRESHOLD` | `0.5` | Score from which `detoxify` flags a turn |
| `GUARDRAIL__CONDUCT_PENALTY_POINTS` | `2` | Penalty points for a flagged turn |
| `TELEMETRY__ENABLED` | `true` | Write traces of tool, resource and model calls |
| `TELEMETRY__TRACE_DIRECTORY` | `runs/traces` | Folder of the trace files, relative to the working folder |
| `TELEMETRY__COST_PER_1K_TOKENS` | `0` | Price of 1,000 tokens, for the cost estimate |

## Errors

A failed tool call returns the error code's name, number and message, plus its details. A failed
command logs them and exits with code 1. Each feature owns a block of a thousand codes. A code is
never reused, and never renumbered or deleted once it is merged into `main`.

| Block | Feature |
|---|---|
| 10000 | generic: internal errors, external requests, model output, data files |
| 11000 | database |
| 12000 | vector store |
| 13000 | debate tools |
| 14000 | claim ledger |
| 15000 | RAG |
| 16000 | toxicity guardrail |
| 17000 | evidence checks |
| 18000 | access policy |
| 19000 | web research (`web/`) |
| 20000 | debates (`debate/`): motions and experiments |

| Code | Name | When |
|---|---|---|
| 10000 | `INTERNAL_ERROR` | an unexpected error; the log holds its traceback |
| 10001 | `EXTERNAL_REQUEST_FAILED` | a request to an external service failed or got an error answer |
| 10002 | `EXTERNAL_REQUEST_UNAUTHORIZED` | an external service answered 401 |
| 10003 | `EXTERNAL_SERVICE_UNREACHABLE` | no connection to an external service, for example the model server isn't running |
| 10004 | `LLM_OUTPUT_INVALID` | the model's answer doesn't have the expected shape, after the retries |
| 10005 | `DATA_FILE_WRITE_FAILED` | a data file, such as a research file, couldn't be written (a path that isn't writable, a full disk) |
| 10006 | `DATA_FILE_UNREADABLE` | a data file, such as `data/factchecks.jsonl`, couldn't be read or has a line of the wrong shape; the details name the line |
| 11000 | `DATABASE_UNAVAILABLE` | the database doesn't answer |
| 11001 | `DATABASE_QUERY_FAILED` | a database operation failed |
| 12000 | `VECTOR_STORE_UNAVAILABLE` | Qdrant doesn't answer |
| 12001 | `VECTOR_STORE_QUERY_FAILED` | a Qdrant operation failed |
| 13000 | `PAGE_NOT_FOUND` | a page can't be fetched or read |
| 13001 | `DEBATE_NOT_FOUND` | a resource names a debate there's no transcript of |
| 14000 | `LEDGER_ENTRY_NOT_FOUND` | an update names a claim the ledger doesn't have |
| 14001 | `LEDGER_ENTRY_EXISTS` | an add names a claim the ledger already has |
| 14002 | `LEDGER_IDEMPOTENCY_KEY_REUSED` | an idempotency key comes back with a different write |
| 14003 | `LEDGER_UPDATE_EMPTY` | an update changes neither the verdict nor the status |
| 15000 | `RAG_INVALID_INPUT` | a document, query, or index profile could not be used |
| 15001 | `RAG_MODEL_UNAVAILABLE` | a local embedding or reranking dependency is missing |
| 16000 | `GUARDRAIL_UNAVAILABLE` | the configured classifier can't run, e.g. detoxify isn't installed |
| 17000 | `QUOTE_NOT_GROUNDED` | a verdict quotes text in no source retrieved or fetched in its debate |
| 17001 | `QUOTE_IS_INJECTION` | a verdict quotes an instruction planted in a web page |
| 18000 | `TOOL_NOT_ALLOWED` | the caller's role may not call the tool |
| 18001 | `ROLE_UNKNOWN` | the connection names no role, or an unknown one |
| 18002 | `WRITE_TOKEN_INVALID` | a write's token is missing, expired, or signed for another write |
| 18003 | `RESOURCE_NOT_ALLOWED` | the caller's role may not read the resource, e.g. the judge and the named transcript |
| 19000 | `SEARCH_PROVIDER_REQUEST_FAILED` | every search provider asked failed or answered in an unexpected shape, rate limits included (DuckDuckGo finding nothing counts, since it throttles the same way); a provider that fails while another answers is skipped and logged |
| 19001 | `PAGE_URL_NOT_ALLOWED` | a page address, or a redirect hop, isn't http(s), has a non-public address (loopback, private, link-local, cloud metadata) or is, or a cached page was read from, a fact-check site while the blocklist is on |
| 19002 | `PAGE_BLOCKED_BY_ROBOTS` | the site's robots.txt disallows the page |
| 19003 | `PAGE_CONTENT_UNSUPPORTED` | the page is neither HTML nor PDF, or over 10 MB |
| 19004 | `PAGE_TEXT_NOT_FOUND` | the page has no readable text, or the PDF can't be read |
| 19005 | `WEB_CACHE_MISS_IN_FROZEN_MODE` | frozen mode is on and the web cache has no answer for the search or page |
| 19006 | `RESEARCH_EVIDENCE_NOT_FOUND` | the research read no page for the motion: every search or page fetch failed, or frozen mode had none cached |
| 19007 | `SEARCH_PROVIDER_NOT_CONFIGURED` | a search named a provider that needs an API key and has none in `WEB__SEARCH_PROVIDERS__<NAME>__API_KEY` |
| 19008 | `FACT_CHECK_API_NOT_CONFIGURED` | `harvest-fact-checks --query` ran without `WEB__FACT_CHECK_API_KEY` |
| 19009 | `FACT_CHECK_API_REQUEST_FAILED` | the Google Fact Check Tools API failed or answered in an unexpected shape (a wrong key, an exhausted quota); the log holds the cause |
| 19010 | `RESEARCH_COVERAGE_EVIDENCE_NOT_FOUND` | `measure-research-coverage` found no motion of golden set G5 with evidence in the store: ingest a research file first |
| 20000 | `MOTION_DATASET_INVALID` | a motion dataset file is missing, can't be read, lacks a column `load-motions` reads, or has a row with an empty value or an unknown stance; the details name the file and the line or columns |
| 20001 | `EXPERIMENT_NOT_READY` | `e7 run` can't start: a model isn't on the model server, or no motion has evidence; the details say which |
| 20002 | `EXPERIMENT_SETTINGS_CHANGED` | the folder of `e7 run` holds debates made with other settings; the details list them |
