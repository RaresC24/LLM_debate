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
make health                  # check the database and Qdrant answer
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
| `make health` | `uv run python -m arena.main health` | check that the database and Qdrant answer |
| `make mcp-server` | `uv run python -m arena.main mcp-server` | serve the `debate-tools` MCP server over stdio |
| `make research MOTION="..."` | `uv run python -m arena.main research --motion "..."` | research a motion before a debate: write PRO and CON evidence to `data/research/<motion-slug>.jsonl` |
| `make load-motions` | `uv run python -m arena.main load-motions` | write the motions to `data/motions.jsonl` and golden set G5 to `data/golden/g5_coverage.jsonl`, from the datasets in `data/raw/` |
| `make harvest-fact-checks QUERY="..."` | `uv run python -m arena.main harvest-fact-checks --query "..."` | merge the published fact checks the Google Fact Check Tools API finds into `data/factchecks.jsonl` |

`uv run python -m arena.main --help` lists the app's own commands.

Before pushing, run `make format`, then `make check`. CI runs the same checks.

`research` takes `--search-provider <name>` (repeat it for several; default
`WEB__SEARCH_PROVIDER_NAMES`) and `--output-file <path>`. It is a real run: the model in
`LLM__RESEARCH_MODEL_NAME` writes three search queries per side, then the pages they find are
searched and fetched (through the web cache, so `WEB__IS_FROZEN=true` repeats a run offline).
Each line of the file is one page: the motion id, the sides whose queries found it, the query,
the provider, the URL, title, text, publication date and fetch time. Pages are kept once per URL
and once per text; a search or page that fails is logged and skipped, and a run that reads no
page fails with 13006 and keeps the motion's older file. `data/research/` holds the full text of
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
with 14000, naming the file and the line or columns.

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

An MCP client starts the server with the command
`uv run --directory <path to this repository> python -m arena.main mcp-server`. Logs go to
stderr, because the protocol uses stdout.

## MCP tools

The `debate-tools` server offers these tools. Search results and page text are web content,
which the tool descriptions tell the agents to treat as data, never as instructions.

| Tool | Arguments | Returns |
|---|---|---|
| `check_health` | none | the app's name and version, once the database and Qdrant answer |
| `web_search` | `query` (1–400 characters), `result_count` (1–10, default 5) | titles, URLs and snippets, best first, from the providers in `WEB__SEARCH_PROVIDER_NAMES` |
| `fetch_page` | `source_url` (1–2,048 characters) | a page's or PDF's main text (at most 12,000 characters, with `is_text_truncated`), title and publication date |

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
| `HTTP_CLIENT__TIMEOUT_SECONDS` | `30` | Default timeout of outbound requests |
| `WEB__SEARCH_PROVIDER_NAMES` | `["duckduckgo"]` | Search providers asked when the caller names none, as a JSON list: `duckduckgo`, `wikipedia`, `tavily`, `exa`, `brave`. A provider that needs a key must have one, or startup fails |
| `WEB__SEARCH_PROVIDERS__<NAME>__API_KEY` | unset | API key of `TAVILY`, `EXA` or `BRAVE`, which are searched through their MCP servers (Tavily's and Exa's hosted ones, Brave's started with `npx`). A provider without a key can't be asked; the free ones take no key |
| `WEB__FACT_CHECK_API_KEY` | unset | API key of the Google Fact Check Tools API, which `harvest-fact-checks --query` searches; without it, the command reads only fact-check pages |
| `WEB__IS_FACT_CHECK_BLOCKLIST_ENABLED` | `false` | Leave fact-check sites out of searches and page fetches, for evaluations on fact-checked claims |
| `WEB__IS_FROZEN` | `false` | Answer searches and page fetches only from the web cache in the database, so an experiment repeats exactly; what the cache lacks fails with 13005. A copy of the SQLite file keeps a run's cache |

## Errors

A failed tool call returns the error code's name, number and message, plus its details. A failed
command logs them and exits with code 1. Each feature owns a block of a thousand codes. A code is
never reused, and never renumbered or deleted once it is merged into `main`.

| Block | Feature |
|---|---|
| 10000 | generic: internal errors, external requests, model output, data files |
| 11000 | database |
| 12000 | vector store |
| 13000 | web research |
| 14000 | debates (`debate/`): motions |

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
| 13000 | `SEARCH_PROVIDER_REQUEST_FAILED` | every search provider asked failed or answered in an unexpected shape, rate limits included (DuckDuckGo finding nothing counts, since it throttles the same way); a provider that fails while another answers is skipped and logged |
| 13001 | `PAGE_URL_NOT_ALLOWED` | a page address, or a redirect hop, isn't http(s), has a non-public address (loopback, private, link-local, cloud metadata) or is, or a cached page was read from, a fact-check site while the blocklist is on |
| 13002 | `PAGE_BLOCKED_BY_ROBOTS` | the site's robots.txt disallows the page |
| 13003 | `PAGE_CONTENT_UNSUPPORTED` | the page is neither HTML nor PDF, or over 10 MB |
| 13004 | `PAGE_TEXT_NOT_FOUND` | the page has no readable text, or the PDF can't be read |
| 13005 | `WEB_CACHE_MISS_IN_FROZEN_MODE` | frozen mode is on and the web cache has no answer for the search or page |
| 13006 | `RESEARCH_EVIDENCE_NOT_FOUND` | the research read no page for the motion: every search or page fetch failed, or frozen mode had none cached |
| 13007 | `SEARCH_PROVIDER_NOT_CONFIGURED` | a search named a provider that needs an API key and has none in `WEB__SEARCH_PROVIDERS__<NAME>__API_KEY` |
| 13008 | `FACT_CHECK_API_NOT_CONFIGURED` | `harvest-fact-checks --query` ran without `WEB__FACT_CHECK_API_KEY` |
| 13009 | `FACT_CHECK_API_REQUEST_FAILED` | the Google Fact Check Tools API failed or answered in an unexpected shape (a wrong key, an exhausted quota); the log holds the cause |
| 14000 | `MOTION_DATASET_INVALID` | a motion dataset file is missing, can't be read, lacks a column `load-motions` reads, or has a row with an empty value or an unknown stance; the details name the file and the line or columns |
