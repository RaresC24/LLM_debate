import re
from collections.abc import Sequence
from math import hypot

from arena.rag.embeddings import Embedder
from arena.rag.models import Chunking

CHUNK_TOKENS = 512
OVERLAP_TOKENS = 64
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+|\n\s*\n")
Span = tuple[int, int]


def sentence_spans(text: str) -> list[Span]:
    spans = []
    start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(text):
        if text[start : boundary.start()].strip():
            spans.append((start, boundary.start()))
        start = boundary.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def _fixed(offsets: Sequence[Span], overlap: int = OVERLAP_TOKENS) -> list[Span]:
    spans = []
    for start in range(0, len(offsets), CHUNK_TOKENS - overlap):
        stop = min(start + CHUNK_TOKENS, len(offsets))
        spans.append((offsets[start][0], offsets[stop - 1][1]))
        if stop == len(offsets):
            break
    return spans


def _bound(text: str, span: Span, embedder: Embedder) -> list[Span]:
    start, end = span
    offsets = embedder.token_offsets(text[start:end])
    if len(offsets) <= CHUNK_TOKENS:
        return [span]
    return [(start + left, start + right) for left, right in _fixed(offsets)]


def _cosine(left: list[float], right: list[float]) -> float:
    norm = hypot(*left) * hypot(*right)
    return sum(a * b for a, b in zip(left, right, strict=True)) / norm if norm else 0


def _semantic(
    text: str, sentences: list[Span], embedder: Embedder, threshold: float
) -> list[Span]:
    spans = [
        part for sentence in sentences for part in _bound(text, sentence, embedder)
    ]
    if not spans:
        return []
    vectors = [
        item.dense
        for item in embedder.encode([text[start:end] for start, end in spans])
    ]
    chunks = []
    start, end = spans[0]
    for n, (left, right) in enumerate(spans[1:], 1):
        if (
            _cosine(vectors[n - 1], vectors[n]) < threshold
            or len(embedder.token_offsets(text[start:right])) > CHUNK_TOKENS
        ):
            chunks.append((start, end))
            start = left
        end = right
    return [*chunks, (start, end)]


def chunk_spans(
    text: str, method: Chunking, embedder: Embedder, semantic_threshold: float
) -> list[Span]:
    if method in {Chunking.FIXED, Chunking.CONTEXTUAL}:
        return _fixed(embedder.token_offsets(text)) or [(0, len(text))]
    sentences = sentence_spans(text)
    if method is Chunking.SEMANTIC:
        return _semantic(text, sentences, embedder, semantic_threshold)
    windows = []
    for center, middle in enumerate(sentences):
        left, right = max(0, center - 2), min(len(sentences) - 1, center + 2)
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
            if center - left >= right - center:
                left += 1
            else:
                right -= 1
        span = (sentences[left][0], sentences[right][1]) if left != right else middle
        windows.extend(_bound(text, span, embedder))
    return list(dict.fromkeys(windows))
