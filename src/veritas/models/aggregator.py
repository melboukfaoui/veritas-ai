"""From sentence-level NLI scores to one claim-level verdict.

Retrieval returns many candidate sentences; most are irrelevant ("neutral"). A small
multinomial logistic regression over summary statistics of the NLI scores (strongest
entailment, strongest contradiction, how many sentences agree, ...) learns how much
evidence is enough. Its logits are then temperature-scaled on held-out claims.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ..data import LABELS
from ..evaluation.calibration import softmax

FEATURES = [
    "max_entail",
    "max_contra",
    "top2_entail",
    "top2_contra",
    "margin",
    "n_entail_gt_0.5",
    "n_contra_gt_0.5",
    "best_doc_rank_inv",
    "n_sentences_log",
]


def claim_features(probs: np.ndarray, doc_ranks: list[int]) -> np.ndarray:
    """probs: (n_sentences, 3) in NLI order (entail, neutral, contra); doc_ranks: 0-based."""
    if len(probs) == 0:
        return np.zeros(len(FEATURES), dtype=np.float32)
    e, c = probs[:, 0], probs[:, 2]
    top_e, top_c = np.sort(e)[::-1], np.sort(c)[::-1]
    best = int(np.argmax(np.maximum(e, c)))
    return np.array(
        [
            top_e[0],
            top_c[0],
            top_e[:2].mean(),
            top_c[:2].mean(),
            top_e[0] - top_c[0],
            (e > 0.5).sum(),
            (c > 0.5).sum(),
            1.0 / (1 + doc_ranks[best]),
            np.log1p(len(probs)),
        ],
        dtype=np.float32,
    )


class Aggregator:
    def __init__(self) -> None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.temperature = 1.0
        self.abstain_below = 0.0

    def fit(self, X: np.ndarray, labels: list[str]) -> Aggregator:
        y = np.array([LABELS.index(lab) for lab in labels])
        self.clf.fit(self.scaler.fit_transform(X), y)
        return self

    def logits(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        z = self.clf.decision_function(self.scaler.transform(X))
        # sklearn orders columns by class index; make sure all 3 exist in LABELS order
        out = np.full((len(X), len(LABELS)), -1e4, dtype=np.float64)
        out[:, self.clf.classes_] = z
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.logits(X) / self.temperature)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> Aggregator:
        return pickle.loads(path.read_bytes())  # only load files you trained yourself
