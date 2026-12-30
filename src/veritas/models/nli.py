"""Natural Language Inference models: P(entailment, neutral, contradiction | premise, hypothesis).

Two implementations behind one interface, so the pipeline can swap them:
  * TfidfNLI        - TF-IDF features + logistic regression (classical baseline)
  * TransformerNLI  - a fine-tuned transformer (DistilBERT) cross-encoder
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np


class NLIModel(Protocol):
    def predict_proba(self, premises: list[str], hypotheses: list[str]) -> np.ndarray: ...


def best_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class TfidfNLI:
    """Separate TF-IDF spaces for premise and hypothesis, plus their element-wise product,
    which lets a linear model see word overlap (the main signal a bag-of-words model has)."""

    def __init__(self, max_features: int = 50_000) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        self.vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=2000)

    def _features(self, premises: list[str], hypotheses: list[str]):
        from scipy.sparse import hstack

        p, h = self.vec.transform(premises), self.vec.transform(hypotheses)
        return hstack([p, h, p.multiply(h)]).tocsr()

    def fit(self, premises: list[str], hypotheses: list[str], labels: list[int]) -> TfidfNLI:
        self.vec.fit(premises + hypotheses)
        self.clf.fit(self._features(premises, hypotheses), labels)
        return self

    def predict_proba(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self._features(premises, hypotheses))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path: Path) -> TfidfNLI:
        return pickle.loads(path.read_bytes())  # only load files you trained yourself


class TransformerNLI:
    def __init__(self, path: str | Path, device: str | None = None, max_len: int = 128) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or best_device()
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path)).to(self.device)
        self.model.eval()

    def logits(self, premises: list[str], hypotheses: list[str], batch: int = 64) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(premises), batch):
                enc = self.tok(
                    premises[i : i + batch],
                    hypotheses[i : i + batch],
                    truncation=True,
                    max_length=self.max_len,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                out.append(self.model(**enc).logits.float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float32)

    def predict_proba(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        z = self.logits(premises, hypotheses)
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)
