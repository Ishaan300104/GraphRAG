"""Retrieval metrics for the eval harness.

Each function takes `retrieved` (an ordered list of items, best first) and `relevant`
(a set/collection of the ground-truth items). Items are typically (document, page) tuples.
"""

from collections.abc import Iterable, Sequence
from typing import Any


def hit_rate_at_k(retrieved: Sequence[Any], relevant: Iterable[Any], k: int) -> float:
    """1.0 if any relevant item appears in the top-k retrieved, else 0.0. Input: retrieved, relevant, k. Output: 0/1."""
    relevant = set(relevant)
    return 1.0 if any(item in relevant for item in retrieved[:k]) else 0.0


def recall_at_k(retrieved: Sequence[Any], relevant: Iterable[Any], k: int) -> float:
    """Fraction of relevant items found in the top-k. Input: retrieved, relevant, k. Output: recall in [0,1]."""
    relevant = set(relevant)
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[Any], relevant: Iterable[Any], k: int) -> float:
    """Fraction of the top-k that are relevant. Input: retrieved, relevant, k. Output: precision in [0,1]."""
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & set(relevant)) / k


def reciprocal_rank(retrieved: Sequence[Any], relevant: Iterable[Any]) -> float:
    """1/rank of the first relevant item (0.0 if none found). Input: retrieved, relevant. Output: RR in [0,1]."""
    relevant = set(relevant)
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean of a list (0.0 if empty). Input: list of numbers. Output: average."""
    return sum(values) / len(values) if values else 0.0
