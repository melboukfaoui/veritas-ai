"""Classification and retrieval metrics (plain Python, no hidden dependencies)."""

from __future__ import annotations

from collections.abc import Hashable, Sequence


def accuracy(y_true: Sequence[Hashable], y_pred: Sequence[Hashable]) -> float:
    return sum(a == b for a, b in zip(y_true, y_pred, strict=True)) / max(1, len(y_true))


def per_class_prf(y_true, y_pred, labels) -> dict:
    out = {}
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred, strict=True))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    return out


def macro_f1(y_true, y_pred, labels=None) -> float:
    labels = labels if labels is not None else sorted(set(y_true) | set(y_pred))
    prf = per_class_prf(y_true, y_pred, labels)
    return sum(v["f1"] for v in prf.values()) / len(labels)


def confusion(y_true, y_pred, labels) -> list[list[int]]:
    idx = {c: i for i, c in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred, strict=True):
        m[idx[t]][idx[p]] += 1
    return m


def recall_at_k(retrieved: Sequence[Sequence[str]], relevant: Sequence[Sequence[str]]) -> float:
    """Mean fraction of relevant ids found in each retrieved list."""
    vals = [len(set(r) & set(g)) / len(g) for r, g in zip(retrieved, relevant, strict=True) if g]
    return sum(vals) / max(1, len(vals))
