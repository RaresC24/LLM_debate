"""Smoke-test a Qwen model as a verifier using one claim and one evidence passage."""

import argparse
import json
from typing import Literal

from arena.exceptions.app_exception import AppException
from arena.tuning.constants import (
    QWEN_NO_THINK_SUFFIX,
    VERIFIER_SMOKE_CLAIM,
    VERIFIER_SMOKE_EVIDENCE_ID,
    VERIFIER_SMOKE_PASSAGE,
    VERIFIER_SMOKE_PROMPT,
    VERIFIER_SMOKE_SCHEMA_NAME,
)
from arena.tuning.data_util.responses import VerifierResponse
from arena.tuning.verifier_client import (
    default_base_url,
    describe_request_error,
    request_answer,
)


class SmokeVerifierResponse(VerifierResponse):
    """Constrain the smoke fixture citation to report-1 or null."""

    evidence_id: Literal["report-1", None]


def verify(model, base_url):
    """Call LM Studio on the fixed tram example and validate its JSON answer.

    This is an API/format smoke test: the known passage contradicts the claim,
    so the expected result is Refuted with evidence_id report-1.
    """
    evidence = (
        f"Claim: {VERIFIER_SMOKE_CLAIM}\n"
        f"{VERIFIER_SMOKE_EVIDENCE_ID}: {VERIFIER_SMOKE_PASSAGE}"
    )
    if "qwen3-1.7b" in model.lower():
        evidence += QWEN_NO_THINK_SUFFIX
    content = request_answer(
        model,
        base_url,
        [
            {"role": "system", "content": VERIFIER_SMOKE_PROMPT},
            {"role": "user", "content": evidence},
        ],
        SmokeVerifierResponse.response_format(VERIFIER_SMOKE_SCHEMA_NAME),
    )
    return SmokeVerifierResponse.model_validate_json(content).model_dump()


if __name__ == "__main__":
    # CLI wrapper: parse model/server settings, run the test, and enforce the
    # known expected verdict and citation before returning success.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact model ID from LM Studio")
    parser.add_argument(
        "--base-url", default=default_base_url(), help="Server URL without /v1"
    )
    args = parser.parse_args()
    try:
        result = verify(args.model, args.base_url)
    except AppException as error:
        _, detail = describe_request_error(error)
        raise SystemExit(f"Verifier request failed: {detail}") from error
    except ValueError as error:
        raise SystemExit(f"Invalid verifier response: {error}") from error
    print(json.dumps(result, indent=2))
    if (
        result["verdict"] != "Refuted"
        or result["evidence_id"] != VERIFIER_SMOKE_EVIDENCE_ID
    ):
        raise SystemExit(
            f"Expected a Refuted verdict citing {VERIFIER_SMOKE_EVIDENCE_ID}."
        )
