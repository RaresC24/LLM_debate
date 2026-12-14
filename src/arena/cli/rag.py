import asyncio
import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

from arena.app_context import AppContext
from arena.cli.command import Command
from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException
from arena.rag.constants import DEFAULT_RESULTS
from arena.rag.evaluation import EvaluationQuery, JudgedQuery, evaluate, pool_candidates
from arena.rag.models import Corpus, Document, Method, SearchRequest
from arena.rag.sources import fetch_document, read_jsonl, text_document


class RagCommand(Command):
    """Run Part 2 workflows with the normal CLI lifecycle and configuration."""

    @property
    def name(self) -> str:
        return "rag"

    @property
    def help_text(self) -> str:
        return "Ingest, search, or evaluate the Qdrant evidence collections"

    def add_arguments(self, argument_parser: ArgumentParser) -> None:
        actions = argument_parser.add_subparsers(dest="action", required=True)
        actions.add_parser(
            "init", help="Create all RAG collections and payload indexes"
        )
        ingest = actions.add_parser("ingest", help="Index documents")
        ingest.add_argument("kind", choices=("url", "file", "text", "jsonl"))
        ingest.add_argument("source", help="Page URL, text, file path, or JSONL path")
        ingest.add_argument("--corpus", choices=list(Corpus), default=Corpus.EVIDENCE)
        ingest.add_argument(
            "--source-url", dest="url", help="Citation URL for text or files"
        )
        ingest.add_argument("--title")
        ingest.add_argument("--motion")
        ingest.add_argument("--debate-id")
        ingest.add_argument("--published-at", help="ISO date or date and time")
        ingest.add_argument("--claim")
        ingest.add_argument("--verdict")

        search = actions.add_parser("search", help="Retrieve scored source passages")
        search.add_argument("query")
        search.add_argument("--corpus", choices=list(Corpus), default=Corpus.EVIDENCE)
        search.add_argument("--method", choices=list(Method), default=Method.RERANK)
        search.add_argument("--limit", type=int, default=DEFAULT_RESULTS)
        search.add_argument("--motion")
        search.add_argument("--domain")
        search.add_argument("--debate-id")
        search.add_argument(
            "--published-from", help="Inclusive ISO date or date and time"
        )
        search.add_argument(
            "--published-to", help="Inclusive ISO date or date and time"
        )

        snapshot = actions.add_parser(
            "snapshot", help="Save a server-side Qdrant snapshot"
        )
        snapshot.add_argument("corpus", choices=list(Corpus))

        pool = actions.add_parser("pool", help="Pool candidates for G2 human review")
        pool.add_argument("input", type=Path, help="Query JSONL")
        pool.add_argument(
            "--methods", nargs="+", choices=list(Method), default=list(Method)
        )

        benchmark = actions.add_parser(
            "evaluate", help="Score retrieval using judged G2 spans"
        )
        benchmark.add_argument("input", type=Path, help="Judged query JSONL")
        benchmark.add_argument(
            "--methods", nargs="+", choices=list(Method), default=list(Method)
        )
        benchmark.add_argument("--experiment", choices=("E1", "E2", "E3"), default="E3")
        benchmark.add_argument("--split", choices=("dev", "test"), default="test")

    async def execute(self, app_context: AppContext, arguments: Namespace) -> None:
        try:
            await self._execute_action(app_context, arguments)
        except (ValueError, OSError) as error:
            raise AppException(
                AppErrorCode.RAG_INVALID_INPUT, [{"reason": str(error)}]
            ) from error

    async def _execute_action(self, app_context: AppContext, args: Namespace) -> None:
        match args.action:
            case "init":
                for corpus in Corpus:
                    await app_context.rag_store.ready(corpus, create=True)
                    print(app_context.rag_store.name(corpus))
            case "ingest":
                await self._ingest(app_context, args)
            case "search":
                request = SearchRequest.model_validate(
                    {
                        "query": args.query,
                        "corpus": args.corpus,
                        "method": args.method,
                        "limit": args.limit,
                        "filters": {
                            "motion": args.motion,
                            "domain": args.domain,
                            "debate_id": args.debate_id,
                            "published_from": args.published_from,
                            "published_to": args.published_to,
                        },
                    }
                )
                result = await app_context.rag_retrieval.search(request)
                print(result.model_dump_json(indent=2))
            case "snapshot":
                name = await app_context.rag_store.snapshot(Corpus(args.corpus))
                print(json.dumps({"snapshot": name}))
            case "pool":
                methods = [Method(method) for method in args.methods]
                for case in read_jsonl(args.input, EvaluationQuery):
                    result = await pool_candidates(
                        app_context.rag_retrieval, case, methods
                    )
                    print(result.model_dump_json())
            case "evaluate":
                report = await evaluate(
                    app_context.rag_retrieval,
                    app_context.rag_settings,
                    list(read_jsonl(args.input, JudgedQuery)),
                    [Method(method) for method in args.methods],
                    args.experiment,
                    args.split,
                )
                print(report.model_dump_json(indent=2))

    @staticmethod
    async def _ingest(app_context: AppContext, args: Namespace) -> None:
        corpus = Corpus(args.corpus)
        metadata = {
            key: value
            for key, value in vars(args).items()
            if key
            in {
                "url",
                "title",
                "motion",
                "debate_id",
                "published_at",
                "claim",
                "verdict",
            }
            and value is not None
        }
        if args.kind == "jsonl":
            for row in read_jsonl(Path(args.source), Document):
                document = Document.model_validate({**row.model_dump(), **metadata})
                result = await app_context.rag_ingestion.ingest(document, corpus)
                print(result.model_dump_json())
            return
        if args.kind == "url":
            document = await fetch_document(
                app_context.http_client, args.source, metadata
            )
        elif args.kind == "file":
            path = await asyncio.to_thread(Path(args.source).resolve)
            text = await asyncio.to_thread(path.read_text, encoding="utf-8-sig")
            document = text_document(text, {"url": path.as_uri(), **metadata})
        else:
            document = text_document(args.source, metadata)
        result = await app_context.rag_ingestion.ingest(document, corpus)
        print(result.model_dump_json())
