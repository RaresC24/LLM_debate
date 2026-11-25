"""Smoke-test a Qwen model as a verifier using one claim and one evidence passage."""
import argparse
import json
import sys
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuning.data_util.responses import CitedVerifierResponse

DEFAULT_BASE_URL = "http://127.0.0.1:1235"
CLAIM = "The city opened three tram stops in 2024."
PASSAGE = "Two tram stops opened in 2024. The third opened in 2025."


class SmokeVerifierResponse(CitedVerifierResponse):
    evidence_id: Literal["report-1", None]


def verify(model, base_url):
    payload = {
        "model": model,
        "stream": False,
        "response_format": SmokeVerifierResponse.response_format("verify_result"),
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Check the claim using only the supplied passage. "
                    "Return Refuted for a contradiction and Unverifiable "
                    "when the evidence cannot resolve the claim. Use a null "
                    "evidence_id for Unverifiable."
                ),
            },
            {"role": "user", "content": f"Claim: {CLAIM}\nreport-1: {PASSAGE}" + ("\n/no_think" if "qwen3-1.7b" in model.lower() else "")},
        ],
    }
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    return SmokeVerifierResponse.model_validate_json(content).model_dump()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact model ID from LM Studio")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Server URL without /v1")
    args = parser.parse_args()
    try:
        result = verify(args.model, args.base_url)
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise SystemExit(f"LM Studio returned HTTP {error.code}: {detail}")
    except OSError as error:
        raise SystemExit(f"Could not reach LM Studio at {args.base_url}: {error}")
    except ValueError as error:
        raise SystemExit(f"Invalid verifier response: {error}")
    print(json.dumps(result, indent=2))
    if result.get("verdict") != "Refuted" or result.get("evidence_id") != "report-1":
        raise SystemExit("Expected a Refuted verdict citing report-1.")
