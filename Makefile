# Shortcuts for the uv, alembic and docker commands; each target is one plain command,
# so it runs the same under cmd, PowerShell and sh. Recipe lines start with a tab.
.DEFAULT_GOAL := help

COMPOSE := docker compose -f dev/docker-compose.yaml
APP := uv run python -m arena.main

.PHONY: help sync format format-check lint lint-fix typecheck test check \
	qdrant-up qdrant-down migrate downgrade-one downgrade-all health mcp-server \
	mcp-server-http telemetry-report debate demo compare-memory research harvest-fact-checks load-motions \
	measure-research-coverage

# $(info) prints through make itself, so help needs no grep or awk; `cd .` is a no-op
# both cmd and sh run as a builtin, so make has a command and prints nothing more.
help:
	$(info make sync           install dependencies, dev tools included)
	$(info make format         sort imports and format the code)
	$(info make format-check   check formatting without changing files)
	$(info make lint           lint with ruff)
	$(info make lint-fix       lint and fix what ruff can)
	$(info make typecheck      typecheck with pyright)
	$(info make test           run the unit tests)
	$(info make check          format-check, lint, typecheck and test, as CI runs them)
	$(info make qdrant-up      start Qdrant on localhost:6333 in Docker)
	$(info make qdrant-down    stop Qdrant; its data volume is kept)
	$(info make migrate        apply every pending migration)
	$(info make downgrade-one  undo the last migration)
	$(info make downgrade-all  undo every migration)
	$(info make health         check that the database, Qdrant and the model server answer)
	$(info make mcp-server ROLE=verifier  serve the debate-tools MCP server over stdio)
	$(info make mcp-server-http  serve it over HTTP at http://127.0.0.1:8000/mcp)
	$(info make telemetry-report  sum the traces into latency, error, token and cost tables)
	$(info make debate         run one debate and print it)
	$(info make demo           open the debate demo page)
	$(info make compare-memory  compare the two memories of the debaters)
	$(info make research MOTION="..."  write PRO and CON evidence on a motion to data/research/)
	$(info make harvest-fact-checks QUERY="..."  merge the Fact Check API's fact checks into data/factchecks.jsonl)
	$(info make load-motions   write data/motions.jsonl and golden set G5 from the datasets in data/raw/)
	$(info make measure-research-coverage  measure how many G5 key points the ingested research covers)
	@cd .

sync:
	uv sync

format:
	uv run ruff check --select I --fix
	uv run ruff format

format-check:
	uv run ruff format --check

lint:
	uv run ruff check

lint-fix:
	uv run ruff check --fix

typecheck:
	uv run pyright

test:
	uv run pytest

check: format-check lint typecheck test

qdrant-up:
	$(COMPOSE) up -d --wait

qdrant-down:
	$(COMPOSE) down

migrate:
	uv run alembic upgrade head

downgrade-one:
	uv run alembic downgrade -1

downgrade-all:
	uv run alembic downgrade base

health:
	$(APP) health

# Silent: make echoes commands to stdout, which carries the MCP protocol.
mcp-server:
	@$(APP) mcp-server $(if $(ROLE),--role $(ROLE))

mcp-server-http:
	$(APP) mcp-server --transport http

# Silent: the token is the only line on stdout, so a script can capture it.
telemetry-report:
	@$(APP) telemetry-report $(ARGS)

debate:
	$(APP) debate

demo:
	uv run streamlit run app/demo.py

# Asks the model server: a real run.
compare-memory:
	$(APP) compare-memory

# Asks the model server and searches the web: a real run.
research:
	$(APP) research --motion "$(MOTION)"

# Calls the Google Fact Check Tools API: a real run.
harvest-fact-checks:
	$(APP) harvest-fact-checks --query "$(QUERY)"

# Reads the datasets downloaded to data/raw/; no network.
load-motions:
	$(APP) load-motions

# Searches the evidence store and asks the model server: a real run.
measure-research-coverage:
	uv run --extra rag python -m arena.main measure-research-coverage
