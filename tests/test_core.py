import numpy as np
import pytest

from veritas.agents.tools import calculator, parse_change_claim
from veritas.evaluation import calibration as cal
from veritas.evaluation.metrics import confusion, macro_f1, recall_at_k
from veritas.retrieval.bm25 import BM25
from veritas.retrieval.hybrid import rrf
from veritas.text import split_sentences, tokenize

# ---------------------------------------------------------------- retrieval


def test_bm25_ranks_relevant_document_first():
    docs = ["the cat sat on the mat", "dogs chase cats in the park", "stock prices fell sharply"]
    bm = BM25(docs)
    assert bm.search("stock prices", k=1)[0][0] == 2
    assert bm.search("cat mat", k=3)[0][0] == 0


def test_bm25_unknown_query_returns_nothing():
    assert BM25(["alpha beta"]).search("zzz", k=5) == []


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 2]])
    assert fused[0][0] == 1  # ranked 1st and 2nd beats 3rd and 1st
    assert {i for i, _ in fused} == {1, 2, 3}


def test_text_helpers():
    assert split_sentences("Revenue was $1.5 million. It grew fast!") == [
        "Revenue was $1.5 million.",
        "It grew fast!",
    ]
    assert "the" not in tokenize("The revenue of the firm")


# ---------------------------------------------------------------- metrics + calibration


def test_metrics():
    y, p = ["a", "a", "b", "b"], ["a", "b", "b", "b"]
    assert confusion(y, p, ["a", "b"]) == [[1, 1], [0, 2]]
    assert macro_f1(y, p, ["a", "b"]) == pytest.approx((2 / 3 + 0.8) / 2)
    assert recall_at_k([["x", "y"], ["z"]], [["y"], ["q"]]) == 0.5


def test_temperature_scaling_fixes_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    logits = rng.normal(0, 1, (2000, 3))
    logits[np.arange(2000), y] += 1.0  # some signal ...
    logits *= 5  # ... but far too confident
    T = cal.fit_temperature(logits, y)
    assert T > 2
    assert cal.ece(cal.softmax(logits / T), y) < cal.ece(cal.softmax(logits), y) / 2
    assert cal.nll(logits, y, T) < cal.nll(logits, y, 1.0)


def test_abstention_threshold_trades_coverage_for_accuracy():
    probs = np.array([[0.95, 0.03, 0.02]] * 50 + [[0.4, 0.35, 0.25]] * 50)
    y = np.array([0] * 50 + [1] * 50)  # confident ones right, unsure ones wrong
    t = cal.pick_abstain_threshold(probs, y, target_acc=0.9)
    assert 0.4 < t <= 0.95
    assert cal.brier(probs, y) > 0


# ---------------------------------------------------------------- calculator tool


DOCS = [
    "In 2024, revenue was $100 million.",
    "Revenue in 2025 was $110 million.",
    "The company has 500 employees.",
]


def test_calculator_contradicts_wrong_percentage():
    r = calculator("The company increased its revenue by 25% in 2025.", DOCS)
    assert r.verdict == "CONTRADICTED"
    assert r.actual_pct == pytest.approx(10.0)
    assert r.evidence == [0, 1]


def test_calculator_supports_right_percentage_and_decreases():
    assert calculator("Revenue grew by 10% in 2025.", DOCS).verdict == "SUPPORTED"
    users = ["Active users were 2.5 million in 2023.", "In 2024 active users were 2 million."]
    assert calculator("Active users fell by 20 percent in 2024.", users).verdict == "SUPPORTED"
    assert calculator("Active users rose by 20% in 2024.", users).verdict == "CONTRADICTED"


def test_calculator_ignores_non_numeric_claims_and_distractors():
    assert parse_change_claim("Aspirin reduces heart attacks.") is None
    assert calculator("Aspirin reduces heart attacks.", DOCS) is None
    docs = ["Globex revenue was $500 million in 2024 and $900 million in 2025."] + DOCS
    r = calculator(
        "Acme revenue increased by 10% in 2025.", ["Acme " + d for d in DOCS[:2]] + docs[:1]
    )
    assert r.verdict == "SUPPORTED"
