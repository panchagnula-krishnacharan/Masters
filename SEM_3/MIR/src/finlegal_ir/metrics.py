"""IR metrics: P@k, Recall@k, MAP, MRR, nDCG@k."""
from __future__ import annotations

import math


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = ranked[:k]
    return sum(1 for d in top if d in relevant) / k if k else 0.0


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in ranked[:k] if d in relevant) / len(relevant)


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for i, doc in enumerate(ranked, 1):
        if doc in relevant:
            hits += 1
            total += hits / i
    return total / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(ranked, 1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1) if d in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, set[str]], k: int = 10) -> dict[str, float]:
    if not run:
        return {}
    keys = [q for q in run if q in qrels]
    n = len(keys) or 1
    return {
        f"P@{k}": sum(precision_at_k(run[q], qrels[q], k) for q in keys) / n,
        f"Recall@{k}": sum(recall_at_k(run[q], qrels[q], k) for q in keys) / n,
        "MAP": sum(average_precision(run[q], qrels[q]) for q in keys) / n,
        "MRR": sum(reciprocal_rank(run[q], qrels[q]) for q in keys) / n,
        f"nDCG@{k}": sum(ndcg_at_k(run[q], qrels[q], k) for q in keys) / n,
    }
