import numpy as np
import pytest

from veritas.data import LABELS
from veritas.models.aggregator import Aggregator, claim_features


class KeywordNLI:
    """Deterministic stand-in for the transformer: entail if every claim word is in the
    sentence, contradict if the sentence contains 'not' plus a claim word, else neutral."""

    def predict_proba(self, premises, hypotheses):
        out = []
        for p, h in zip(premises, hypotheses, strict=True):
            pw = set(p.lower().replace(".", "").split())
            hw = set(h.lower().replace(".", "").split()) - {"the", "a", "is"}
            if hw <= pw and "not" not in pw:
                out.append([0.9, 0.05, 0.05])
            elif "not" in pw and hw & pw:
                out.append([0.05, 0.05, 0.9])
            else:
                out.append([0.05, 0.9, 0.05])
        return np.array(out)


@pytest.fixture
def nli():
    return KeywordNLI()


@pytest.fixture
def aggregator():
    """An aggregator trained on synthetic feature rows that mimic the three verdicts."""
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(60):
        for label, row in [
            ("SUPPORTED", [0.9, 0.05, 0.05]),
            ("CONTRADICTED", [0.05, 0.05, 0.9]),
            ("NOT_ENOUGH_INFO", [0.05, 0.9, 0.05]),
        ]:
            probs = np.array([row] + [[0.05, 0.9, 0.05]] * 5) + rng.normal(0, 0.02, (6, 3))
            X.append(claim_features(np.clip(probs, 0, 1), list(range(6))))
            y.append(label)
    agg = Aggregator().fit(np.array(X), y)
    assert set(agg.clf.classes_) == {0, 1, 2} and len(LABELS) == 3
    return agg
