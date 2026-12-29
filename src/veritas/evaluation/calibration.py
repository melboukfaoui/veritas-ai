"""Confidence calibration: temperature scaling, ECE, Brier score, and abstention.

A model is calibrated when "80% confident" means right 80% of the time. Temperature
scaling (Guo et al., 2017) divides the logits by one scalar T fitted on held-out data;
it fixes over/under-confidence without changing which class is predicted.
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    p = softmax(logits / T)
    return float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Minimise validation NLL over T (1-D, so a fine log-spaced grid is exact enough)."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 400))
    return float(min(grid, key=lambda T: nll(logits, y, T)))


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error: |accuracy - confidence| averaged over confidence bins."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def brier(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def reliability_table(probs: np.ndarray, y: np.ndarray, n_bins: int = 5) -> list[dict]:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(m.sum()),
                    "confidence": float(conf[m].mean()),
                    "accuracy": float(correct[m].mean()),
                }
            )
    return rows


def risk_coverage(probs: np.ndarray, y: np.ndarray) -> list[tuple[float, float, float]]:
    """(threshold, coverage, accuracy on answered) when abstaining below each threshold."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    out = []
    for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
        m = conf >= t
        if m.any():
            out.append((float(t), float(m.mean()), float(correct[m].mean())))
    return out


def pick_abstain_threshold(probs: np.ndarray, y: np.ndarray, target_acc: float) -> float:
    """Lowest confidence threshold whose answered set reaches `target_acc` on validation."""
    for t, _cov, acc in risk_coverage(probs, y):
        if acc >= target_acc:
            return t
    return 1.0
