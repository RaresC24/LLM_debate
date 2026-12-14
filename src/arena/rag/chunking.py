import re
from collections.abc import Sequence
from math import hypot

from .constants import (
    CHUNK_TOKENS,
    OVERLAP_TOKENS,
    SENTENCE_WINDOW_RADIUS,
)
from .embeddings import Embedder
from .models import Chunking

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+|\n\s*\n")
Span = tuple[int, int]


def sentence_spans(text: str) -> list[Span]:
    """Find approximate sentence boundaries in a string.

    Args:
        text: Input text to scan for punctuation or blank line separators.

    Returns:
        A list of half-open character spans, excluding the separators.
    """
    # Keep offsets so callers can recover the source text by slicing.
    spans = []
    start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(text):
        # The match covers the separator. End the sentence before that whitespace.
        if text[start : boundary.start()].strip():
            spans.append((start, boundary.start()))
        start = boundary.end()
    # The final sentence may end without a separator, so check the remaining text.
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _fixed(offsets: Sequence[Span], text_length: int) -> list[Span]:
    """Split token offsets into overlapping windows.

    Args:
        offsets: Character start and end for each token, in order.
        text_length: Number of characters in the input text.

    Returns:
        Half-open character spans for windows of up to 512 tokens.
    """
    # The stride is smaller than the window so adjacent passages share context.
    spans = []
    for start in range(0, len(offsets), CHUNK_TOKENS - OVERLAP_TOKENS):
        # start and stop are token indices. stop is exclusive.
        stop = min(start + CHUNK_TOKENS, len(offsets))
        # Each offsets entry is (character_start, character_end). The first and
        # last windows also include any text before or after the token offsets.
        left = offsets[start][0] if start else 0
        right = text_length if stop == len(offsets) else offsets[stop - 1][1]
        spans.append((left, right))
        if stop == len(offsets):
            break
    return spans


def _bound(text: str, span: Span, embedder: Embedder) -> list[Span]:
    """Keep a span intact when it fits, or split it into smaller spans.

    Args:
        text: Full text that the span refers to.
        span: Half-open start and end positions within text.
        embedder: Supplies tokenizer offsets for the selected embedding model.

    Returns:
        One or more half-open spans in the full text's coordinate system.
    """
    # Tokenizing a slice resets its character positions to zero.
    start, end = span
    offsets = embedder.token_offsets(text[start:end])
    if len(offsets) <= CHUNK_TOKENS:
        return [span]
    # For example, local span (0, 20) becomes (100, 120) if the slice starts at 100.
    return [
        (start + left, start + right) for left, right in _fixed(offsets, end - start)
    ]


def _cosine(left: list[float], right: list[float]) -> float:
    """Measure how closely two vectors point in the same direction.

    Args:
        left: First vector.
        right: Second vector with the same number of values.

    Returns:
        Cosine similarity, or zero when either vector has zero length.
    """
    # Dividing by both lengths removes the effect of vector magnitude.
    norm = hypot(*left) * hypot(*right)
    return sum(a * b for a, b in zip(left, right, strict=True)) / norm if norm else 0


def _semantic(
    text: str, sentences: list[Span], embedder: Embedder, threshold: float
) -> list[Span]:
    """Group adjacent sentence pieces by similarity and token count.

    Args:
        text: Input text to slice.
        sentences: Candidate character spans in reading order.
        embedder: Supplies token offsets and dense vectors.
        threshold: Minimum cosine similarity for grouping adjacent pieces.

    Returns:
        Half-open character spans covering the resulting chunks.
    """
    # Split oversized sentences first so every piece can fit in a chunk.
    spans = [
        part for sentence in sentences for part in _bound(text, sentence, embedder)
    ]
    if not spans:
        return []
    # Embed the pieces in order so vectors[n] corresponds to spans[n].
    vectors = [
        item.dense
        for item in embedder.encode([text[start:end] for start, end in spans])
    ]
    chunks = []
    start, end = spans[0]
    for n, (left, right) in enumerate(spans[1:], 1):
        # Compare neighboring pieces for a topic change, but count tokens across
        # the entire proposed chunk, from the current start through the new piece.
        if (
            _cosine(vectors[n - 1], vectors[n]) < threshold
            or len(embedder.token_offsets(text[start:right])) > CHUNK_TOKENS
        ):
            chunks.append((start, end))
            start = left
        end = right
    # The loop saves chunks when it starts a new one. Append the last one here.
    return [*chunks, (start, end)]


def chunk_spans(
    text: str, method: Chunking, embedder: Embedder, semantic_threshold: float
) -> list[Span]:
    """Choose passage boundaries using the configured chunking strategy.

    Args:
        text: Text to split, usually normalized by ingestion.
        method: Strategy to use for choosing boundaries.
        embedder: Supplies token offsets and, in semantic mode, vectors.
        semantic_threshold: Minimum similarity used by semantic chunking.

    Returns:
        Half-open character spans in the supplied text.
    """
    # Fixed and contextual modes share boundaries. Ingestion adds contextual headers.
    if method in {Chunking.FIXED, Chunking.CONTEXTUAL}:
        return _fixed(embedder.token_offsets(text), len(text)) or [(0, len(text))]
    sentences = sentence_spans(text)
    if method is Chunking.SEMANTIC:
        return _semantic(text, sentences, embedder, semantic_threshold)
    windows = []
    for center, middle in enumerate(sentences):
        # These are inclusive sentence indices. Clamp them to the document edges.
        left, right = (
            max(0, center - SENTENCE_WINDOW_RADIUS),
            min(len(sentences) - 1, center + SENTENCE_WINDOW_RADIUS),
        )
        # Keep the center sentence and trim its neighbors until the window fits.
        while left < right:
            if (
                len(
                    embedder.token_offsets(
                        text[sentences[left][0] : sentences[right][1]]
                    )
                )
                <= CHUNK_TOKENS
            ):
                break
            # Drop the more distant edge first. A tie drops the left edge.
            if center - left >= right - center:
                left += 1
            else:
                right -= 1
        span = (sentences[left][0], sentences[right][1]) if left != right else middle
        # If the center sentence alone is too long, split it by token count.
        windows.extend(_bound(text, span, embedder))
    # Adjacent centers can produce the same window near the document edges.
    return list(dict.fromkeys(windows))
