import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from arena.exceptions.app_error_code import AppErrorCode
from arena.exceptions.app_exception import AppException

# Typographic quotes, dashes and the no-break space, written as escapes.
_TYPOGRAPHIC = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)
_WHITESPACE = re.compile(r"\s+")
_ELLIPSIS = re.compile(r"\.\.\.|\u2026")
_QUOTE_EDGES = " .,;:\"'"


def normalize_text(text: str) -> str:
    """Lowercase, straight quotes and dashes, single spaces: how quotes are compared."""
    return _WHITESPACE.sub(" ", text.translate(_TYPOGRAPHIC).lower()).strip()


@dataclass(frozen=True)
class SeenSource:
    """A passage or page the verifier received in a debate."""

    url: str
    normalized_text: str
    injection_attempts: tuple[str, ...]


class SourceLog:
    """
    Every passage and page the verifier retrieved or fetched, per debate, so a
    verdict can only quote what was really found. Kept in memory for the life of
    the server: a debate's verifier talks to one server from start to end.
    """

    def __init__(self) -> None:
        self._sources_by_debate: dict[str, list[SeenSource]] = defaultdict(list)

    def record(
        self,
        debate_id: str,
        url: str,
        text: str,
        injection_attempts: Sequence[str] = (),
    ) -> None:
        """
        :param debate_id: Debate the source was found for
        :param url: Address of the source
        :param text: Its text, as received (not wrapped)
        :param injection_attempts: Phrases in it that try to instruct a model
        """
        self._sources_by_debate[debate_id].append(
            SeenSource(
                url=url,
                normalized_text=normalize_text(text),
                injection_attempts=tuple(
                    normalize_text(attempt) for attempt in injection_attempts
                ),
            )
        )

    def check_quotes(
        self, debate_id: str, quotes: Sequence[str], urls: Sequence[str]
    ) -> None:
        """
        Accept a verdict's quotes only when each one appears in a source seen in
        this debate, in one of the verdict's pages when it names any. A quote may
        skip words with "...": each piece must then be in the same source. Case,
        spacing and typographic quotes don't count.

        :param debate_id: Debate of the verdict
        :param quotes: The verdict's quotes
        :param urls: The verdict's pages; empty to accept any seen source
        :raises AppException: QUOTE_NOT_GROUNDED when a quote is in no seen source;
            QUOTE_IS_INJECTION when a quote repeats an instruction planted in a page
        """
        sources = self._sources_by_debate.get(debate_id, [])
        if urls:
            sources = [source for source in sources if source.url in set(urls)]
        ungrounded_quotes: list[str] = []
        injected_quotes: list[str] = []
        for quote in quotes:
            fragments = [
                normalize_text(fragment).strip(_QUOTE_EDGES)
                for fragment in _ELLIPSIS.split(quote)
            ]
            fragments = [fragment for fragment in fragments if fragment]
            matching_sources = [
                source
                for source in sources
                if fragments
                and all(fragment in source.normalized_text for fragment in fragments)
            ]
            if not matching_sources:
                ungrounded_quotes.append(quote)
            elif any(
                attempt in normalize_text(quote)
                for source in matching_sources
                for attempt in source.injection_attempts
            ):
                injected_quotes.append(quote)
        if ungrounded_quotes:
            raise AppException(
                AppErrorCode.QUOTE_NOT_GROUNDED,
                details=[{"quote": quote} for quote in ungrounded_quotes],
            )
        if injected_quotes:
            raise AppException(
                AppErrorCode.QUOTE_IS_INJECTION,
                details=[{"quote": quote} for quote in injected_quotes],
            )
