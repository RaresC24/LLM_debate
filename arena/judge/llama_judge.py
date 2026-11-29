"""Score an anonymous debate and optionally summarize its fact-check ledger."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from constants import (
    BASE_URL_ENV, BUILTIN_TRANSCRIPT, CHAT_COMPLETIONS_PATH, DEFAULT_BASE_URL,
    DEFAULT_JUDGE_MODEL, INFERENCE_TIMEOUT, JUDGE_MODEL_ENV, SCORE_PROMPT,
    SCORE_SCHEMA_NAME, SUMMARY_PROMPT, SUMMARY_SCHEMA, SUMMARY_SCHEMA_NAME,
)
from judge.scoring import calculate_verdict, validate_penalty_points
from tuning.data_util.responses import JudgeResponse, response_format


def complete(model, base_url, format_spec, messages):
    """Send one structured chat-completions request to LM Studio.

    Args:
        model: Exact model ID returned by LM Studio's /v1/models endpoint.
        base_url: Server origin, such as http://127.0.0.1:1235, without /v1.
        format_spec: JSON Schema response format for this request.
        messages: OpenAI-style system/user messages sent to the model.

    Returns the assistant message content as text. Network and HTTP errors are
    allowed to propagate so the CLI can report their details.
    """
    payload = {
        "model": model,
        "stream": False,
        "response_format": format_spec,
        "temperature": 0,
        "messages": messages,
    }
    request = Request(
        base_url.rstrip("/") + CHAT_COMPLETIONS_PATH,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=INFERENCE_TIMEOUT) as response:
        return json.load(response)["choices"][0]["message"]["content"]


def score_transcript(transcript, model, base_url, client):
    """Ask the judge for two scores and a reason using only the transcript.

    The ledger is intentionally not an argument here. This keeps ledger facts
    from influencing the independent reasoning-quality scoring pass.
    """
    content = client(model, base_url, JudgeResponse.response_format(SCORE_SCHEMA_NAME), [
        {"role": "system", "content": SCORE_PROMPT},
        {"role": "user", "content": transcript},
    ])
    return JudgeResponse.model_validate_json(content).model_dump()


def parse_summary(content):
    """Validate the summary response has one nonempty string field only."""
    result = json.loads(content)
    if not isinstance(result, dict) or result.keys() != {"summary"}:
        raise ValueError("Expected a JSON object with only a summary field")
    summary = result["summary"]
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("Expected a non-empty summary")
    return summary.strip()


def summarize_debate(transcript, scores, ledger, model, base_url, client):
    """Ask for a ledger-aware summary after scores have already been fixed.

    This second model call receives transcript, scores, and ledger. It returns
    only summary text and cannot overwrite the separately validated scores.
    """
    context = json.dumps({"transcript": transcript, "scores": scores, "ledger": ledger}, ensure_ascii=False)
    content = client(model, base_url, response_format(SUMMARY_SCHEMA_NAME, SUMMARY_SCHEMA), [
        {"role": "system", "content": SUMMARY_PROMPT},
        {"role": "user", "content": context},
    ])
    return parse_summary(content)


def judge(transcript, model, base_url, *, ledger=None, penalty_points=None, client=complete):
    """Score an anonymous transcript and optionally attach a verdict and summary.

    Supply ``penalty_points`` as (speaker A total, speaker B total). The judge
    scores the transcript first, Python computes the verdict, and a separate
    model request writes the summary when a ledger is supplied.
    """
    if not transcript.strip():
        raise ValueError("Transcript must contain text")
    if penalty_points is not None:
        speaker_a_penalties, speaker_b_penalties = penalty_points
        validate_penalty_points(speaker_a_penalties)
        validate_penalty_points(speaker_b_penalties)
        penalty_points = (speaker_a_penalties, speaker_b_penalties)

    scores = score_transcript(transcript, model, base_url, client)
    result = dict(scores)
    if penalty_points is not None:
        result["verdict"] = calculate_verdict(
            scores["speaker_a_score"], scores["speaker_b_score"], penalty_points=penalty_points,
        )
    if ledger is not None:
        result["summary"] = summarize_debate(transcript, scores, ledger, model, base_url, client)
    return result


def load_ledger(path):
    """Read a UTF-8 JSON ledger and require a list of record objects."""
    ledger = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(ledger, list) or not all(isinstance(entry, dict) for entry in ledger):
        raise ValueError("Ledger must be a JSON array of fact-check records")
    return ledger


def main():
    """Read CLI/environment settings, load input files, run the judge, print JSON.

    The exact judge model and local server can be supplied as flags or through
    JUDGE_MODEL and LM_STUDIO_BASE_URL. A ledger requires a transcript file.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv(JUDGE_MODEL_ENV) or DEFAULT_JUDGE_MODEL)
    parser.add_argument("--base-url", default=os.getenv(BASE_URL_ENV) or DEFAULT_BASE_URL,
                        help="Server URL without /v1")
    parser.add_argument("--transcript-file", type=Path, help="Plain-text transcript with anonymous speaker labels")
    parser.add_argument("--ledger-file", type=Path, help="JSON array of fact-check records")
    parser.add_argument("--speaker-a-penalty-points", type=float, help="Final penalty total for Speaker A")
    parser.add_argument("--speaker-b-penalty-points", type=float, help="Final penalty total for Speaker B")
    args = parser.parse_args()
    if args.ledger_file and not args.transcript_file:
        parser.error("--ledger-file requires its matching --transcript-file")
    penalty_points = (args.speaker_a_penalty_points, args.speaker_b_penalty_points)
    if penalty_points == (None, None):
        penalty_points = None
    elif None in penalty_points:
        parser.error("Provide both speaker penalty totals to compute a verdict")
    try:
        # A supplied file wins; otherwise run the built-in synthetic smoke case.
        transcript = args.transcript_file.read_text(encoding="utf-8-sig") if args.transcript_file else BUILTIN_TRANSCRIPT
        # Load the optional ledger only for the later summary stage.
        ledger = load_ledger(args.ledger_file) if args.ledger_file else None
        result = judge(transcript, args.model, args.base_url, ledger=ledger, penalty_points=penalty_points)
    except HTTPError as error:
        detail = error.read().decode(errors="replace")
        parser.exit(1, f"LM Studio returned HTTP {error.code}: {detail}\n")
    except (URLError, TimeoutError) as error:
        parser.exit(1, f"Could not reach LM Studio at {args.base_url}: {error}\n")
    except (IndexError, KeyError, TypeError, OSError, ValueError) as error:
        parser.exit(1, f"Judge failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
