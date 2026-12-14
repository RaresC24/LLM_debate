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
| `make debate` | `uv run python -m arena.main debate` | run one debate and print it; see Debates |
| `make demo` | `uv run streamlit run app/demo.py` | open the demo page: a live debate, or a replay |

`uv run python -m arena.main --help` lists the app's own commands.

Before pushing, run `make format`, then `make check`. CI runs the same checks.

An MCP client starts the server with the command
`uv run --directory <path to this repository> python -m arena.main mcp-server`. Logs go to
stderr, because the protocol uses stdout.

## Debates

`uv run python -m arena.main debate "<motion>" --rounds 3` runs a debate between two
players on the model server; the database and Qdrant aren't needed. The code is in
`src/arena/debate/`. `host.py` runs these steps and saves after each one:

```text
answer -> speak -> check -> remember -> answer -> speak -> ... -> answer -> judge
```

- **answer:** the next player retracts or defends, once, each of its refuted claims
- **speak:** it gives a speech, knowing the summary, the last speech and the refuted claims
- **check:** the fact-checker and the insult check read the speech
- **remember:** the summary is updated
- **judge:** the judge scores the arguments and `scoring.py` computes the winner

The same command continues a debate that stopped, or shows a finished one again. `--new`
starts it over. The fact-checker (P4), the insult check (P3) and the judge (P6) aren't
connected yet: without `--fake` nothing is checked and nobody wins, and with `--fake` the
verdicts and scores are made up. Their interfaces are in `checkers.py`, and
`AppContext.build_debate_host` is the place to plug them in.

The players read a short **summary** of the debate and the opponent's last speech. With
`--memory trimming` they read only the last 2 speeches, word for word. To compare the two:

```bash
uv run python -m arena.main compare-memory
```

It gives both memories the same 8 speeches, which have 16 known points, and prints how
many points the next player can still see, how many words it reads and the time spent.
It shows what is remembered, not which memory makes a player debate better.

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
| `HTTP_CLIENT__TIMEOUT_SECONDS` | `30` | Default timeout of outbound requests |
| `DEBATE__MODEL_NAME` | `qwen3.5-4b` | Model of the debaters, as the model server names it |
| `DEBATE__SAVE_FILE` | `runs/debates.sqlite` | SQLite file of the saved debates |

## Errors

A failed tool call returns the error code's name, number and message, plus its details. A failed
command logs them and exits with code 1. Each feature owns a block of a thousand codes. A code is
never reused, and never renumbered or deleted once it is merged into `main`.

| Block | Feature |
|---|---|
| 10000 | generic: internal errors, external requests, model output |
| 11000 | database |
| 12000 | vector store |

| Code | Name | When |
|---|---|---|
| 10000 | `INTERNAL_ERROR` | an unexpected error; the log holds its traceback |
| 10001 | `EXTERNAL_REQUEST_FAILED` | a request to an external service failed or got an error answer |
| 10002 | `EXTERNAL_REQUEST_UNAUTHORIZED` | an external service answered 401 |
| 10003 | `EXTERNAL_SERVICE_UNREACHABLE` | no connection to an external service, for example the model server isn't running |
| 10004 | `LLM_OUTPUT_INVALID` | the model's answer doesn't have the expected shape, after the retries |
| 11000 | `DATABASE_UNAVAILABLE` | the database doesn't answer |
| 11001 | `DATABASE_QUERY_FAILED` | a database operation failed |
| 12000 | `VECTOR_STORE_UNAVAILABLE` | Qdrant doesn't answer |
| 12001 | `VECTOR_STORE_QUERY_FAILED` | a Qdrant operation failed |
