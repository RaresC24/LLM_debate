from collections.abc import Sequence
from math import ceil, log2
from statistics import mean, median
from time import perf_counter
from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from .ingest import normalize_text
from .models import (
    Corpus,
    Evidence,
    Method,
    NonEmptyText,
    SearchFilters,
    SearchRequest,
)
from .retrieve import Retrieval
from .settings import RagSettings

Split = Literal["dev", "test"]


class EvaluationQuery(SearchRequest):
    """Search request with a stable case ID and dataset split."""

    id: NonEmptyText
    split: Split


class JudgedSpan(BaseModel):
    """Reference quote with its source, human relevance grade, and annotators."""

    url: NonEmptyText
    quote: NonEmptyText
    relevance: int = Field(default=1, ge=1, le=3)
    annotators: list[str] = Field(default_factory=list)


class JudgedQuery(EvaluationQuery):
    """Evaluation query with the source quotes reviewers marked relevant."""

    relevant: list[JudgedSpan]  # An explicit empty list marks an unanswerable query.

    @model_validator(mode="after")
    def unique_spans(self) -> Self:
        """Require distinct reference judgments for each query.

        Args:
            self: Judged query after its relevant spans have been parsed.

        Returns:
            The same model. Raises ValueError for duplicate URL and normalized quote
            pairs.
        """
        # Normalize whitespace so formatting differences do not create extra judgments.
        keys = {(item.url, normalize_text(item.quote)) for item in self.relevant}
        if len(keys) != len(self.relevant):
            raise ValueError(f"{self.id}: relevance judgments must be unique")
        return self


class PooledPassage(BaseModel):
    """A source passage and its one-based rank for each method that found it."""

    url: str
    quote: str
    start: int
    end: int
    ranks: dict[Method, int]


class CandidatePool(BaseModel):
    """Passages from multiple methods grouped for review of one query."""

    id: str
    query: str
    split: Split
    corpus: Corpus
    filters: SearchFilters
    candidates: list[PooledPassage]


async def pool_candidates(
    retrieval: Retrieval, case: EvaluationQuery, methods: Sequence[Method]
) -> CandidatePool:
    """Combine retrieval candidates for reviewers to annotate.

    Args:
        retrieval: Service used to search the corpus.
        case: Query, corpus, split, result limit, and filters to use.
        methods: Retrieval methods to run, with repeats ignored.

    Returns:
        A CandidatePool with source passages and one-based ranks by method.
    """
    # Merge identical source spans while preserving the ranks from each method.
    candidates: dict[tuple[str, int, int, str], PooledPassage] = {}
    for method in dict.fromkeys(methods):
        hits = await retrieval.search(case.model_copy(update={"method": method}))
        for rank, hit in enumerate(hits.evidence, 1):
            key = (hit.url, hit.start, hit.end, hit.text)
            if key not in candidates:
                candidates[key] = PooledPassage(
                    url=hit.url, quote=hit.text, start=hit.start, end=hit.end, ranks={}
                )
            candidates[key].ranks[method] = rank
    return CandidatePool(
        id=case.id,
        query=case.query,
        split=case.split,
        corpus=case.corpus,
        filters=case.filters,
        candidates=list(candidates.values()),
    )


class RankingMetrics(BaseModel):
    """Retrieval quality metrics for one answerable query."""

    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_10: float


def score_ranking(
    hits: Sequence[Evidence], relevant: Sequence[JudgedSpan]
) -> RankingMetrics:
    """Measure retrieval quality against human-judged source quotes.

    Args:
        hits: Evidence in returned rank order.
        relevant: Nonempty reference list of URL, quote, and relevance labels.

    Returns:
        Recall at 5, reciprocal rank, and normalized discounted cumulative gain at 10.
    """
    # Match quotes within the same URL and credit each judged span once.
    if not relevant:
        raise ValueError("An answerable query needs at least one judged span")
    remaining = set(range(len(relevant)))
    normalized_gold = [normalize_text(item.quote).casefold() for item in relevant]
    relevant_in_top_5 = 0
    reciprocal_rank = dcg = 0.0
    for rank, hit in enumerate(hits, 1):
        normalized_hit = normalize_text(hit.text).casefold()
        matches = [
            index
            for index in sorted(remaining)
            if relevant[index].url == hit.url
            and normalized_gold[index] in normalized_hit
        ]
        if not matches:
            continue
        # A hit can recover several quotes, but only its best grade contributes to DCG.
        best_grade = max(relevant[index].relevance for index in matches)
        remaining.difference_update(matches)
        if rank <= 5:
            relevant_in_top_5 += len(matches)
        if reciprocal_rank == 0:
            reciprocal_rank = 1 / rank
        if rank <= 10:
            dcg += (2**best_grade - 1) / log2(rank + 1)
    ideal = sorted((item.relevance for item in relevant), reverse=True)[:10]
    idcg = sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(ideal, 1))
    return RankingMetrics(
        recall_at_5=relevant_in_top_5 / len(relevant),
        reciprocal_rank=reciprocal_rank,
        ndcg_at_10=dcg / idcg,
    )


class EvaluationRow(BaseModel):
    """One search outcome, including latency and whether it abstained."""

    id: str
    latency_ms: float
    metrics: RankingMetrics | None
    abstained: bool
    needs_web: bool


class MethodReport(BaseModel):
    """Aggregate metrics and per-query rows for one retrieval method."""

    method: Method
    recall_at_5: float | None
    mrr: float | None
    ndcg_at_10: float | None
    median_latency_ms: float
    p95_latency_ms: float
    unanswerable_abstention_rate: float | None
    queries: list[EvaluationRow]


class EvaluationReport(BaseModel):
    """Experiment results for one split, including its active RAG profile."""

    experiment: Literal["E1", "E2", "E3"]
    split: Split
    profile: RagSettings
    methods: list[MethodReport]


async def evaluate(
    retrieval: Retrieval,
    settings: RagSettings,
    cases: Sequence[JudgedQuery],
    methods: Sequence[Method],
    experiment: Literal["E1", "E2", "E3"],
    split: Split,
) -> EvaluationReport:
    """Run retrieval on a labeled split and aggregate quality and latency.

    Args:
        retrieval: Service that runs every requested search.
        settings: Index and search profile recorded in the report.
        cases: Judged queries from dev or test.
        methods: Retrieval methods to compare, with repeats ignored.
        experiment: Report label E1, E2, or E3.
        split: Dataset partition to evaluate.

    Returns:
        An EvaluationReport with per-query outputs and method summaries.
    """
    # Evaluate one split at a time and require unique IDs for its result rows.
    selected = [case for case in cases if case.split == split]
    if not selected or len({case.id for case in selected}) != len(selected):
        raise ValueError(f"The {split} split needs at least one query and unique IDs")
    reports = []
    for method in dict.fromkeys(methods):
        rows = []
        for case in selected:
            request = case.model_copy(update={"method": method, "limit": 10})
            started = perf_counter()
            result = await retrieval.search(request)
            elapsed_ms = (perf_counter() - started) * 1000
            # Evaluate unanswerable queries using abstention.
            metrics = (
                score_ranking(result.evidence, case.relevant) if case.relevant else None
            )
            rows.append(
                EvaluationRow(
                    id=case.id,
                    latency_ms=elapsed_ms,
                    metrics=metrics,
                    abstained=not result.evidence,
                    needs_web=result.needs_web,
                )
            )
        answerable = [row.metrics for row in rows if row.metrics is not None]
        unanswerable = [row for row in rows if row.metrics is None]
        times = sorted(row.latency_ms for row in rows)
        reports.append(
            MethodReport(
                method=method,
                recall_at_5=mean(row.recall_at_5 for row in answerable)
                if answerable
                else None,
                mrr=mean(row.reciprocal_rank for row in answerable)
                if answerable
                else None,
                ndcg_at_10=mean(row.ndcg_at_10 for row in answerable)
                if answerable
                else None,
                median_latency_ms=median(times),
                p95_latency_ms=times[ceil(0.95 * len(times)) - 1],
                unanswerable_abstention_rate=(
                    mean(int(row.abstained) for row in unanswerable)
                    if unanswerable
                    else None
                ),
                queries=rows,
            )
        )
    return EvaluationReport(
        experiment=experiment, split=split, profile=settings, methods=reports
    )
