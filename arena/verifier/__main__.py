"""Try the claim extractor by hand:

    python -m arena.verifier extract "France gets 70% of its electricity from nuclear."
    python -m arena.verifier extract --baseline "..."
    python -m arena.verifier extract --server lmstudio --model qwen3-8b "..."
"""

from __future__ import annotations

import argparse
import json
import os
import time

from arena.core.schemas import Side, Turn
from arena.verifier.baseline import RegexClaimExtractor
from arena.verifier.extract import LLMClaimExtractor

SERVERS = {"ollama": "http://localhost:11434/v1", "lmstudio": "http://localhost:1234/v1"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m arena.verifier")
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("extract", help="extract the claims from one turn")
    ex.add_argument("text")
    ex.add_argument("--side", choices=["PRO", "CON"], default="PRO")
    ex.add_argument("--baseline", action="store_true", help="use the regex baseline, no model")
    ex.add_argument("--model", default=os.getenv("ARENA_VERIFIER_MODEL", "qwen3:8b"))
    ex.add_argument("--think", action="store_true", help="let Qwen3 reason before answering")
    ex.add_argument("--server", default=None,
                    help="ollama, lmstudio or a full URL (default: $ARENA_MODEL_SERVER, else ollama)")
    args = parser.parse_args(argv)

    turn = Turn(debate_id="cli", turn_id="t1", speaker="A", side=Side(args.side), round=1,
                text=args.text)
    if args.baseline:
        extractor = RegexClaimExtractor()
    else:
        from arena.core.llm import OpenAIBackend

        backend = OpenAIBackend(args.model, SERVERS.get(args.server, args.server))
        extractor = LLMClaimExtractor(backend, think=args.think, fallback=RegexClaimExtractor())

    start = time.perf_counter()
    claims = extractor.extract(turn)
    seconds = time.perf_counter() - start
    for claim in claims:
        print(json.dumps(claim.model_dump(mode="json"), ensure_ascii=False))
    note = " (the model failed, so the baseline answered)" if getattr(
        extractor, "used_fallback", False) else ""
    print(f"-- {len(claims)} claims in {seconds:.1f}s{note}")


if __name__ == "__main__":
    main()
