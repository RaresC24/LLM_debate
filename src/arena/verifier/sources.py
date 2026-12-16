from __future__ import annotations

import re

_NOT_A_NAME = {"A", "An", "The", "According", "In", "On", "By", "From"}


def source_names(source: str) -> list[str]:
    """The words that name a cited source: "a 2023 MIT study" -> ["MIT"], "the IEA"
    -> ["IEA"], "the International Energy Agency" -> ["International", "Energy",
    "Agency"]. A source with no name ("a recent study", "experts") gives [], and
    the fabricated-source rule doesn't apply."""
    words = re.findall(r"[A-Za-z][\w&.'-]*", source)
    names = [
        re.sub(r"'s$", "", w).rstrip(".,'")
        for w in words
        if any(c.isupper() for c in w)
    ]
    return [w for w in names if w and w not in _NOT_A_NAME]


def mentions(text: str, names: list[str]) -> bool:
    """True if `text` names the source: every name word appears as a whole word. An
    acronym ("MIT", "IEA") must match exactly; other words ignore case."""
    if not names:
        return False
    for name in names:
        flags = 0 if name.isupper() else re.IGNORECASE
        if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, flags):
            return False
    return True
