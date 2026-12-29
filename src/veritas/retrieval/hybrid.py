"""Hybrid retrieval: BM25 + dense, fused with Reciprocal Rank Fusion (Cormack et al., 2009).

RRF only uses ranks, so the two retrievers' incomparable score scales don't matter.
"""

from __future__ import annotations

from collections import defaultdict

from ..data import Document
from .bm25 import BM25
from .dense import DenseIndex


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    """mode: 'bm25', 'dense' or 'hybrid'."""

    def __init__(
        self,
        docs: list[Document],
        mode: str = "hybrid",
        dense: DenseIndex | None = None,
        **dense_kwargs,
    ) -> None:
        self.docs = docs
        self.mode = mode
        texts = [f"{d.title}. {d.text}" if d.title else d.text for d in docs]
        self.bm25 = BM25(texts) if mode in ("bm25", "hybrid") else None
        self.dense = dense
        if self.dense is None and mode in ("dense", "hybrid"):
            self.dense = DenseIndex(texts, **dense_kwargs)

    def search(self, query: str, k: int = 10, depth: int = 100) -> list[tuple[int, float]]:
        if self.mode == "bm25":
            return self.bm25.search(query, k)
        if self.mode == "dense":
            return self.dense.search(query, k)
        lists = [
            [i for i, _ in self.bm25.search(query, depth)],
            [i for i, _ in self.dense.search(query, depth)],
        ]
        return rrf(lists)[:k]
