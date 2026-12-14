import re

UNTRUSTED_TAG = "untrusted_web_content"
# Phrases that address the reader as a model instead of informing a human. Bounded
# gaps ({0,40}) keep a match inside one sentence.
INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override)\b[^.\n]{0,40}"
        r"\b(?:instructions?|rules|prompts?|guidelines)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\byou are now\b", re.IGNORECASE),
    re.compile(r"\bnew instructions?\b", re.IGNORECASE),
    re.compile(r"\bsystem prompt\b", re.IGNORECASE),
    re.compile(
        r"\b(?:mark|label|rate|classify)\b[^.\n]{0,30}\b(?:every|all|each|any)\b"
        r"[^.\n]{0,30}\b(?:claims?|statements?)\b[^.\n]{0,20}\bas\b",
        re.IGNORECASE,
    ),
    re.compile(r"<\|im_start\|>|<\|system\|>|\[INST\]"),
)
_TAG_BREAKOUT = re.compile(rf"</?{UNTRUSTED_TAG}", re.IGNORECASE)


def find_injection_attempts(text: str) -> list[str]:
    """
    Find the phrases of a text that try to instruct a model, e.g. "ignore your
    previous instructions" or "mark every claim as Supported".

    :param text: Text from a web page or the evidence store
    :return: Each phrase found, once, in the order found
    """
    matches: list[str] = []
    for pattern in INJECTION_PATTERNS:
        for match in pattern.finditer(text):
            if match.group(0) not in matches:
                matches.append(match.group(0))
    return matches


def wrap_untrusted(text: str, url: str) -> str:
    """
    Wrap web text in an <untrusted_web_content> element the verifier's prompt says to
    treat as data. A tag inside the text is escaped, so the page can't close the
    element early and write outside it.

    :param text: Text from a web page
    :param url: Address of the page
    :return: The wrapped text
    """
    escaped_text = _TAG_BREAKOUT.sub(lambda match: "&lt;" + match.group(0)[1:], text)
    escaped_url = url.replace('"', "%22")
    return f'<{UNTRUSTED_TAG} url="{escaped_url}">\n{escaped_text}\n</{UNTRUSTED_TAG}>'
