"""Smoke-test a Qwen model as a verifier using one claim and one evidence passage."""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from constants import (
    BASE_URL_ENV, CHAT_COMPLETIONS_PATH, DEFAULT_BASE_URL, INFERENCE_TIMEOUT,
    VERIFIER_SMOKE_CLAIM, VERIFIER_SMOKE_EVIDENCE_ID, VERIFIER_SMOKE_PASSAGE,
    VERIFIER_SMOKE_PROMPT, VERIFIER_SMOKE_SCHEMA_NAME,
)
from tuning.data_util.responses import CitedVerifierResponse

class SmokeVerifierResponse(CitedVerifierResponse):
    """Constrain the smoke fixture citation to report-1 or null."""
    evidence_id: Literal["report-1", None]


def verify(model, base_url):
    """Call LM Studio on the fixed tram example and validate its JSON answer.

    This is an API/format smoke test: the known passage contradicts the claim,
    so the expected result is Refuted with evidence_id report-1.
    """
    evidence = f"Claim: {VERIFIER_SMOKE_CLAIM}\n{VERIFIER_SMOKE_EVIDENCE_ID}: {VERIFIER_SMOKE_PASSAGE}"
    if "qwen3-1.7b" in model.lower():
        evidence += "\n/no_think"
    payload = {
        "model": model,
        "stream": False,
        "response_format": SmokeVerifierResponse.response_format(VERIFIER_SMOKE_SCHEMA_NAME),
        "temperature": 0,
        "messages": [
            {"role": "system", "content": VERIFIER_SMOKE_PROMPT},
            {"role": "user", "content": evidence},
        ],
    }
    # The configured base URL is the server origin; append the API route here.
    request = Request(
        base_url.rstrip("/") + CHAT_COMPLETIONS_PATH,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=INFERENCE_TIMEOUT) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    return SmokeVerifierResponse.model_validate_json(content).model_dump()


if __name__ == "__main__":
    # CLI wrapper: parse model/server settings, run the test, and enforce the
    # known expected verdict and citation before returning success.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact model ID from LM Studio")
    parser.add_argument("--base-url", default=os.getenv(BASE_URL_ENV) or DEFAULT_BASE_URL,
                        help="Server URL without /v1")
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
    if result["verdict"] != "Refuted" or result["evidence_id"] != VERIFIER_SMOKE_EVIDENCE_ID:
        raise SystemExit(f"Expected a Refuted verdict citing {VERIFIER_SMOKE_EVIDENCE_ID}.")
