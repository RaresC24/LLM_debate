import hashlib
import json
import re
from pathlib import Path

from mcp.server.mcpserver import Context

from arena.app_context import AppContext
from arena.models.ledger import DebateSide
from arena.models.transcript import TranscriptModel

DOCUMENTS_DIRECTORY = Path(__file__).resolve().parents[1] / "documents"
RUBRIC_FILE_NAME = "rubric_v1.md"
SCORING_FILE_NAME = "scoring_v1.md"
ANONYMOUS_SPEAKERS = ("Speaker 1", "Speaker 2")
# Only the protocol's own capitalised labels: "pro-nuclear" stays as it is.
_SIDE_LABEL = re.compile(r"\b(?:PRO|CON)\b")


def read_rubric() -> str:
    """The judge's rubric (v1): the criteria, their weights and how to score."""
    return (DOCUMENTS_DIRECTORY / RUBRIC_FILE_NAME).read_text(encoding="utf-8")


def read_scoring() -> str:
    """The scoring rules (v1): the final-score formula and the penalty per verdict."""
    return (DOCUMENTS_DIRECTORY / SCORING_FILE_NAME).read_text(encoding="utf-8")


async def read_transcript(debate_id: str, context: Context[AppContext]) -> str:
    """Everything said in the debate so far, with each speaker's side."""
    backends = context.request_context.lifespan_context.debate_tool_backends
    transcript = await backends.transcript_reader.read(debate_id)
    return render_transcript(transcript, {DebateSide.PRO: "PRO", DebateSide.CON: "CON"})


async def read_anonymised_transcript(
    debate_id: str, context: Context[AppContext]
) -> str:
    """
    The transcript with the sides hidden behind "Speaker 1" and "Speaker 2", for the
    judge. Which side is which depends on the debate id, not on who spoke first.
    """
    backends = context.request_context.lifespan_context.debate_tool_backends
    transcript = await backends.transcript_reader.read(debate_id)
    speaker_labels = build_anonymous_speaker_labels(debate_id)
    return _SIDE_LABEL.sub(
        lambda match: speaker_labels[DebateSide(match.group(0))],
        render_transcript(transcript, speaker_labels),
    )


async def read_ledger(debate_id: str, context: Context[AppContext]) -> str:
    """Every checked claim of the debate, with its verdict and status, as JSON."""
    ledger_service = context.request_context.lifespan_context.build_ledger_service()
    ledger_entries = await ledger_service.get_ledger(debate_id, with_history=False)
    return json.dumps(
        [ledger_entry.model_dump(mode="json") for ledger_entry in ledger_entries],
        indent=2,
    )


def build_anonymous_speaker_labels(debate_id: str) -> dict[DebateSide, str]:
    """
    Map the sides to "Speaker 1" and "Speaker 2", swapped for about half the debate
    ids, so the judge can't learn that Speaker 1 is always PRO.

    :param debate_id: Id of the debate
    :return: The label of each side
    """
    swap = hashlib.sha256(debate_id.encode()).digest()[0] % 2 == 1
    first_label, second_label = (
        reversed(ANONYMOUS_SPEAKERS) if swap else ANONYMOUS_SPEAKERS
    )
    return {DebateSide.PRO: first_label, DebateSide.CON: second_label}


def render_transcript(
    transcript: TranscriptModel, speaker_labels: dict[DebateSide, str]
) -> str:
    """
    Write a transcript as markdown: the motion, then each turn under its round.

    :param transcript: The transcript
    :param speaker_labels: How each side is named
    :return: The markdown
    """
    lines = [f"# Debate {transcript.debate_id}", "", f"Motion: {transcript.motion}"]
    current_round: int | None = None
    for turn in transcript.turns:
        if turn.round != current_round:
            current_round = turn.round
            heading = f"Round {turn.round}" if turn.round else "Closing statements"
            lines += ["", f"## {heading}"]
        lines += [
            "",
            f"**{speaker_labels[turn.speaker]}** ({turn.turn_id}): {turn.text}",
        ]
    return "\n".join(lines) + "\n"
