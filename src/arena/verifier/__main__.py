"""

python -m arena.verifier extract "France gets 70% of its electricity from nuclear."
python -m arena.verifier extract --baseline "..." python -m arena.verifier check
"Germany shut its last three reactors in April 2023." python -m arena.verifier check
--budget 4 --think "..." python -m arena.verifier check --method fixed "..."     (or
--method nli: no language model) python -m arena.verifier verify --side CON "Germany
shut its reactors in 2023. Shame." python -m arena.verifier verify --method nli "..."
python -m arena.verifier extract --server lmstudio --model qwen3-8b "..."
"""

from __future__ import annotations

import argparse
import json
import os
import time

from arena.verifier.baseline import RegexClaimExtractor
from arena.verifier.extract import LLMClaimExtractor
from arena.verifier.models import Claim, ClaimKind, Side, Turn
from arena.verifier.tools import MAX_TOOL_CALLS

SERVERS = {
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
}


def _model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model", default=os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b")
    )
    parser.add_argument(
        "--think", action="store_true", help="let Qwen3 reason before answering"
    )
    parser.add_argument(
        "--server",
        default=None,
        help="ollama, lmstudio or a full URL (default: $ARENA_MODEL_SERVER, "
        "else ollama)",
    )


def _backend(args: argparse.Namespace):
    from arena.verifier.llm import OpenAIBackend

    # a reasoning trace needs room: 1024 tokens can run out before the JSON answer
    return OpenAIBackend(
        args.model,
        SERVERS.get(args.server, args.server),
        max_tokens=8192 if args.think else 1024,
    )


def _checker_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--method",
        choices=["agent", "fixed", "nli"],
        default="agent",
        help="the agent, or a baseline: the fixed pipeline or NLI (DeBERTa)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="verdict samples to vote on (the agent only; 1 = no vote)",
    )
    _model_options(parser)


def _checker(args: argparse.Namespace, tools=None):
    """The claim checker for --method, on the fake tools unless `tools` is given."""
    from arena.verifier.fakes import fake_toolbox

    if args.method == "nli":
        from arena.verifier.nli import DebertaNLI, NLIBaseline

        return NLIBaseline(DebertaNLI(), tools or fake_toolbox())
    if args.method == "fixed":
        from arena.verifier.fixed import FixedPipeline

        return FixedPipeline(_backend(args), tools or fake_toolbox(), think=args.think)
    from arena.verifier.agent import ClaimAgent

    # the CLI plays the orchestrator's part and allows writes, so a cited web page is
    # ingested
    return ClaimAgent(
        _backend(args),
        tools or fake_toolbox(ingest_token="cli"),
        max_calls=args.budget,
        think=args.think,
        samples=args.samples,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m arena.verifier")
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract", help="extract the claims from one turn")
    ex.add_argument("text")
    ex.add_argument("--side", choices=["PRO", "CON"], default="PRO")
    ex.add_argument(
        "--baseline", action="store_true", help="use the regex baseline, no model"
    )
    _model_options(ex)
    ck = sub.add_parser("check", help="check one claim with the fake tools")
    ck.add_argument("text")
    ck.add_argument(
        "--budget", type=int, default=MAX_TOOL_CALLS, help="tool calls allowed"
    )
    _checker_options(ck)
    vf = sub.add_parser(
        "verify", help="verify a whole turn: extract the claims, check each one"
    )
    vf.add_argument("text")
    vf.add_argument("--side", choices=["PRO", "CON"], default="PRO")
    vf.add_argument(
        "--budget", type=int, default=MAX_TOOL_CALLS, help="tool calls per claim"
    )
    _checker_options(vf)
    rc = sub.add_parser(
        "recheck", help="check a claim, then recheck it against a defence"
    )
    rc.add_argument("text")
    rc.add_argument(
        "--defence", required=True, help="the debater's defence, e.g. with a URL"
    )
    rc.add_argument("--source", default=None, help="the source the claim cites, if any")
    rc.add_argument(
        "--budget", type=int, default=MAX_TOOL_CALLS, help="tool calls per check"
    )
    _model_options(rc)
    rc.set_defaults(method="agent", samples=3)
    g3 = sub.add_parser(
        "g3", help="run golden set G3: do planted false claims get refuted?"
    )
    g3.add_argument(
        "--budget", type=int, default=MAX_TOOL_CALLS, help="tool calls per claim"
    )
    g3.add_argument("--limit", type=int, default=None, help="only the first N debates")
    g3.add_argument(
        "--output", default=None, help="write every row and the metrics as JSON"
    )
    _checker_options(g3)
    args = parser.parse_args(argv)
    commands = {
        "extract": extract,
        "check": check,
        "verify": verify,
        "recheck": defend,
        "g3": golden,
    }
    commands[args.command](args)


def extract(args: argparse.Namespace) -> None:
    turn = Turn(
        debate_id="cli",
        turn_id="t1",
        speaker="A",
        side=Side(args.side),
        round=1,
        text=args.text,
    )
    if args.baseline:
        extractor = RegexClaimExtractor()
    else:
        extractor = LLMClaimExtractor(
            _backend(args), think=args.think, fallback=RegexClaimExtractor()
        )
    start = time.perf_counter()
    claims = extractor.extract(turn)
    seconds = time.perf_counter() - start
    for claim in claims:
        print(json.dumps(claim.model_dump(mode="json"), ensure_ascii=False))
    note = (
        " (the model failed, so the baseline answered)"
        if getattr(extractor, "used_fallback", False)
        else ""
    )
    print(f"-- {len(claims)} claims in {seconds:.1f}s{note}")


def check(args: argparse.Namespace) -> None:
    claim = Claim(
        claim_id="t1-c1",
        turn_id="t1",
        text=args.text,
        kind=ClaimKind.FACTUAL,
        priority=1,
    )
    checker = _checker(args)
    start = time.perf_counter()
    run = checker.check(claim)
    seconds = time.perf_counter() - start
    for n, call in enumerate(run.calls, start=1):
        outcome = "ok" if call.ok else f"error: {call.error}"
        print(
            f"[{n}] {call.tool} {json.dumps(call.args, ensure_ascii=False)} -> "
            f"{outcome}"
        )
    print(json.dumps(run.verdict.model_dump(mode="json"), ensure_ascii=False))
    for part in run.parts:
        print(
            f"   part {part.verdict.claim_id}: {part.verdict.label.value} "
            f"(votes: {', '.join(v.value for v in part.votes) or 'none'})"
        )
    votes = f", votes: {', '.join(v.value for v in run.votes)}" if run.votes else ""
    print(
        f"-- {len(run.calls)} tool calls in {seconds:.1f}s ({args.method}, route: "
        f"{run.route}{votes})"
    )


def verify(args: argparse.Namespace) -> None:
    from arena.verifier.verifier import Verifier

    turn = Turn(
        debate_id="cli",
        turn_id="t1",
        speaker="A",
        side=Side(args.side),
        round=1,
        text=args.text,
    )
    extractor = LLMClaimExtractor(
        _backend(args), think=args.think, fallback=RegexClaimExtractor()
    )
    verifier = Verifier(extractor, _checker(args))
    start = time.perf_counter()
    verdicts = verifier.verify_turn(turn)
    seconds = time.perf_counter() - start
    for claim, run in zip(verifier.last_claims, verifier.last_runs, strict=True):
        v = run.verdict
        print(f"{claim.claim_id} [{claim.kind.value}, p{claim.priority}] {claim.text}")
        print(
            f"   -> {v.label.value} via {run.route}, {len(run.calls)} tool calls, "
            f"confidence "
            f"{v.confidence}: {v.rationale}"
        )
        for quote, url in zip(v.quotes, v.urls, strict=False):
            print(f'      "{quote}" {url}')
    print(f"-- {len(verdicts)} verdicts in {seconds:.1f}s ({args.method})")


def golden(args: argparse.Namespace) -> None:
    from pathlib import Path

    from arena.verifier.g3 import evaluate, g3_toolbox, load_g3
    from arena.verifier.verifier import Verifier

    debates = load_g3()[: args.limit]
    extractor = LLMClaimExtractor(
        _backend(args), think=args.think, fallback=RegexClaimExtractor()
    )
    verifier = Verifier(extractor, _checker(args, g3_toolbox()))

    def progress(debate, report):
        rows = [r for r in report.rows if r.debate_id == debate.debate_id]
        hits = sum(r.detected for r in rows if r.planted)
        print(
            f"{debate.debate_id}: {hits} of {sum(r.planted for r in rows)} planted "
            f"claims "
            f"refuted",
            flush=True,
        )

    report = evaluate(verifier, debates, progress)
    m = report.metrics()
    print(
        f"-- detection recall {m['detection_recall']} on {m['planted']} planted claims "
        f"({args.method}), false alarms {m['false_alarms']} on {m['true']} true "
        f"claims, "
        f"{m['seconds']}s"
    )
    for kind, recall in m["recall_by_type"].items():
        print(f"   {kind:20} {recall}")
    print(
        f"   extracted {m['extracted']}, exact label {m['exact_label']}, "
        f"true claims supported {m['true_supported']}"
    )
    if args.output:
        Path(args.output).write_text(report.to_json(), encoding="utf-8")
        print(f"-- written to {args.output}")


def defend(args: argparse.Namespace) -> None:
    from arena.verifier.feedback import correction
    from arena.verifier.recheck import recheck

    turn = Turn(
        debate_id="cli",
        turn_id="t1",
        speaker="A",
        side=Side.PRO,
        round=1,
        text=args.text,
    )
    claim = Claim(
        claim_id="t1-c1",
        turn_id="t1",
        text=args.text,
        kind=ClaimKind.FACTUAL,
        priority=1,
        named_source=args.source,
    )
    from arena.verifier.agent import ClaimAgent

    agent = _checker(args)
    if not isinstance(agent, ClaimAgent):  # only the agent can read a defence
        raise SystemExit("recheck needs the agent")
    first = agent.check(claim).verdict
    print(f"check:   {first.label.value} ({first.confidence}): {first.rationale}")
    fix = correction(turn, claim, first)
    if fix is not None:
        print(f"shown:   {fix.text}")
    result = recheck(agent, claim, first, args.defence)
    print(f"recheck: {result.outcome}: {result.message}")


if __name__ == "__main__":
    main()
