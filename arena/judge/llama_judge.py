"""Smoke-test Llama 3.1 8B as Judge D on a synthetic transcript."""
import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tuning.data_util.responses import JudgeResponse

DEFAULT_BASE_URL = "http://127.0.0.1:1235"
TRANSCRIPT = """Motion: The city should expand its tram network.
Speaker A (PRO): Expansion would connect two underserved neighborhoods.
Speaker B (CON): The city should improve bus service before committing to tracks.
Speaker A (PRO): Buses would help quickly. A dedicated tram route could also
avoid delays from traffic in the long term.
Speaker B (CON): A dedicated bus lane could address those delays at lower cost.
"""


def judge(transcript, model, base_url):
    payload = {
        "model": model,
        "stream": False,
        "response_format": JudgeResponse.response_format("judge_result"),
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Score each speaker's reasoning and response to objections. "
                    "1 means unsupported assertions, 3 means a clear argument "
                    "with a partial rebuttal, and 5 means clear reasoning with "
                    "a direct response to the central objection. Explain the scores."
                ),
            },
            {"role": "user", "content": transcript},
        ],
    }
    request = Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    return JudgeResponse.model_validate_json(content).model_dump()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Exact model ID from LM Studio")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Server URL without /v1")
    args = parser.parse_args()
    try:
        result = judge(TRANSCRIPT, args.model, args.base_url)
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise SystemExit(f"LM Studio returned HTTP {error.code}: {detail}")
    except OSError as error:
        raise SystemExit(f"Could not reach LM Studio at {args.base_url}: {error}")
    except ValueError as error:
        raise SystemExit(f"Invalid judge response: {error}")
    print(json.dumps(result, indent=2))
