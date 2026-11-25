"""Seeded selection and claim-aware splitting of training examples."""

from collections import defaultdict, deque
from collections.abc import Sequence
from random import Random
from unicodedata import normalize

from .models import TrainingExample


def normalized_claim(claim: str) -> str:
    return " ".join(normalize("NFKC", claim).casefold().split())


def select_pilot_examples(
    examples: Sequence[TrainingExample], size: int = 256, *, seed: int = 42
) -> list[TrainingExample]:
    """Sample across verdicts in round-robin order until the requested size is reached."""
    if not 1 <= size <= len(examples):
        raise ValueError("Pilot size must be between 1 and the number of examples")

    by_verdict = defaultdict(list)
    for example in examples:
        by_verdict[example.parse_response().verdict].append(example)

    rng = Random(seed)
    groups = deque()
    for verdict in sorted(by_verdict):
        group = by_verdict[verdict]
        rng.shuffle(group)
        groups.append(group)

    selected = []
    for _ in range(size):
        group = groups.popleft()
        selected.append(group.pop())
        if group:
            groups.append(group)
    rng.shuffle(selected)
    return selected


def split_train_validation(
    examples: Sequence[TrainingExample], validation_fraction: float = 0.1, *, seed: int = 42
) -> tuple[list[TrainingExample], list[TrainingExample]]:
    """Hold out a fraction of unique claims, keeping duplicates in the same split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("Validation fraction must be strictly between 0 and 1")
    keyed_examples = [(normalized_claim(row.parse_input().claim), row) for row in examples]
    claims = sorted({claim for claim, _ in keyed_examples})
    if len(claims) < 2:
        raise ValueError("At least two unique claims are required to split the dataset")

    Random(seed).shuffle(claims)
    count = min(len(claims) - 1, max(1, round(len(claims) * validation_fraction)))
    validation_claims = set(claims[:count])
    train = [row for claim, row in keyed_examples if claim not in validation_claims]
    validation = [row for claim, row in keyed_examples if claim in validation_claims]
    return train, validation
