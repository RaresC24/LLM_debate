from pathlib import Path
from string import Template
from typing import Literal

PROMPTS_DIRECTORY = Path(__file__).resolve().parents[1] / "prompts"


def render_prompt(prompt_name: str, **values: str) -> str:
    """
    Fill a versioned prompt file's $placeholders.

    :param prompt_name: File name without .md, e.g. "debater_v1"
    :param values: The value of each placeholder
    :return: The prompt text
    :raises KeyError: when a placeholder has no value
    """
    template_text = (PROMPTS_DIRECTORY / f"{prompt_name}.md").read_text(
        encoding="utf-8"
    )
    return Template(template_text).substitute(values)


def debater_v1(motion: str, side: Literal["PRO", "CON"]) -> str:
    """System prompt of a debater (v1): the side, the turn length and the rules on
    claims, retractions and conduct."""
    return render_prompt("debater_v1", motion=motion, side=side)


def verifier_v1(motion: str) -> str:
    """System prompt of the verifier (v1): the order of sources, the labels and the
    fabricated-source rule."""
    return render_prompt("verifier_v1", motion=motion)


def verifier_v2(motion: str, debate_id: str) -> str:
    """System prompt of the verifier (v2): v1, plus passing the debate id so quotes
    can be checked, and how untrusted and injected web text is marked."""
    return render_prompt("verifier_v2", motion=motion, debate_id=debate_id)


def judge_v1(motion: str) -> str:
    """System prompt of the judge (v1): score the anonymised transcript with the
    rubric, then read the ledger for the summary."""
    return render_prompt("judge_v1", motion=motion)
