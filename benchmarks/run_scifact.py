"""End-to-end benchmark on SciFact.

For every NLI model (TF-IDF+LR, DistilBERT stage 1, DistilBERT stage 2):
  1. sentence-level NLI on SciFact dev rationales (is the classifier itself any good?)
  2. claim-level verdicts with retrieved evidence (hybrid top-k), aggregator fitted on
     SciFact train, temperature + abstention threshold fitted on a held-out part of train
  3. the same with oracle evidence (the cited abstracts): an upper bound for retrieval
  4. the full agent (iterative retrieval + calculator + abstention): accuracy, coverage, latency

SciFact dev is the test set (the official test split is unlabeled); nothing is tuned on it.

    python benchmarks/run_scifact.py --models tfidf=models/tfidf.pkl stage2=models/nli-stage2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from veritas.agents.verifier import VerificationAgent
from veritas.data import LABELS, load_claims, load_corpus, scifact_sentence_pairs, split_train_val
from veritas.evaluation import calibration as cal
from veritas.evaluation.metrics import accuracy, confusion, macro_f1, per_class_prf
from veritas.models.aggregator import Aggregator, claim_features
from veritas.models.nli import TfidfNLI, TransformerNLI
from veritas.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]


class CachedNLI:
    """Memoize (premise, hypothesis) -> probs; the agent re-reads the same sentences."""

    def __init__(self, model) -> None:
        self.model, self.cache = model, {}

    def predict_proba(self, premises, hypotheses):
        todo = [
            (p, h) for p, h in zip(premises, hypotheses, strict=True) if (p, h) not in self.cache
        ]
        todo = list(dict.fromkeys(todo))
        if todo:
            out = self.model.predict_proba([p for p, _ in todo], [h for _, h in todo])
            self.cache.update(zip(todo, out, strict=True))
        return np.array([self.cache[(p, h)] for p, h in zip(premises, hypotheses, strict=True)])


def load_nli(path: str):
    p = ROOT / path
    return TfidfNLI.load(p) if p.suffix == ".pkl" else TransformerNLI(p)


def features(claims, doc_lists, docs, nli) -> np.ndarray:
    """One feature row per claim from the sentences of its candidate documents."""
    X = []
    for c, doc_idx in zip(claims, doc_lists, strict=True):
        prem, ranks = [], []
        for rank, i in enumerate(doc_idx):
            prem += docs[i].sentences
            ranks += [rank] * len(docs[i].sentences)
        probs = nli.predict_proba(prem, [c.text] * len(prem)) if prem else np.zeros((0, 3))
        X.append(claim_features(probs, ranks))
    return np.array(X)


def label_ids(claims) -> np.ndarray:
    return np.array([LABELS.index(c.label) for c in claims])


def report(y, probs) -> dict:
    yt = [LABELS[i] for i in y]
    yp = [LABELS[i] for i in probs.argmax(1)]
    return {
        "macro_f1": macro_f1(yt, yp, LABELS),
        "accuracy": accuracy(yt, yp),
        "per_class": per_class_prf(yt, yp, LABELS),
        "confusion": confusion(yt, yp, LABELS),
        "ece": cal.ece(probs, y),
        "brier": cal.brier(probs, y),
    }


def run_model(name, path, docs, by_id, retriever, splits, k, target_acc, max_iters=3):
    train, val, test = splits
    nli = CachedNLI(load_nli(path))
    out: dict = {"model": name, "path": path}

    # 1. sentence-level NLI on dev rationale pairs
    pairs = scifact_sentence_pairs(test, by_id)
    p = nli.predict_proba([a for a, _, _ in pairs], [b for _, b, _ in pairs])
    yt = [y for _, _, y in pairs]
    yp = list(p.argmax(1))
    out["sentence_nli"] = {
        "n": len(pairs),
        "macro_f1": macro_f1(yt, yp),
        "accuracy": accuracy(yt, yp),
    }

    # 2. claim level, retrieved evidence
    idx = {d.doc_id: i for i, d in enumerate(docs)}
    # The agent reads k, 2k or 3k documents depending on how many searches it needs, so the
    # aggregator is trained and calibrated on evidence pools of all three sizes.
    depth = k * max_iters
    retrieved = {c.id: [i for i, _ in retriever.search(c.text, depth)] for c in train + val + test}
    sizes = [k * (i + 1) for i in range(max_iters)]

    def pooled(cs):
        Xs = [features(cs, [retrieved[c.id][:n] for c in cs], docs, nli) for n in sizes]
        return np.vstack(Xs), np.concatenate([label_ids(cs)] * len(sizes))

    t0 = time.perf_counter()
    X_train, y_train = pooled(train)
    X_val, y_val = pooled(val)
    feat_time = time.perf_counter() - t0
    X = {"test": features(test, [retrieved[c.id][:k] for c in test], docs, nli), "val": X_val}
    y = {"test": label_ids(test), "val": y_val}

    agg = Aggregator().fit(X_train, [LABELS[i] for i in y_train])
    agg.temperature = cal.fit_temperature(agg.logits(X["val"]), y["val"])
    val_probs = agg.predict_proba(X["val"])
    agg.abstain_below = cal.pick_abstain_threshold(val_probs, y["val"], target_acc)

    agg.temperature, T = 1.0, agg.temperature
    raw = agg.predict_proba(X["test"])
    agg.temperature = T
    calibrated = agg.predict_proba(X["test"])
    out["retrieved"] = report(y["test"], calibrated)  # one search, top-k documents
    out["retrieved"]["ece_before_temperature"] = cal.ece(raw, y["test"])
    out["retrieved"]["brier_before_temperature"] = cal.brier(raw, y["test"])
    out["temperature"] = T
    out["abstain_below"] = agg.abstain_below
    out["risk_coverage"] = [
        {"threshold": t, "coverage": cv, "accuracy": a}
        for t, cv, a in cal.risk_coverage(calibrated, y["test"])
    ]
    out["reliability"] = cal.reliability_table(calibrated, y["test"])

    # 3. oracle evidence: the abstracts cited for the claim
    oracle = lambda cs: [[idx[d] for d in c.cited_doc_ids if d in idx] for c in cs]  # noqa: E731
    Xo = {s: features(cs, oracle(cs), docs, nli) for s, cs in [("train", train), ("test", test)]}
    agg_o = Aggregator().fit(Xo["train"], [c.label for c in train])
    out["oracle"] = report(y["test"], agg_o.predict_proba(Xo["test"]))

    # 4. the agent (iterative search, abstention); NLI cache cleared so latency is honest
    nli.cache.clear()
    agent = VerificationAgent(retriever, nli, agg, k=k)
    preds, conf, iters, abstained, lat = [], [], [], [], []
    for c in test:
        t = time.perf_counter()
        v = agent.verify(c.text)
        lat.append(time.perf_counter() - t)
        preds.append(v.label)
        conf.append(v.confidence)
        abstained.append(v.abstained)
        iters.append(sum(s.action == "search+read" for s in v.trace))
    yt = [c.label for c in test]
    answered = [i for i, a in enumerate(abstained) if not a]
    # the same agent without abstention, for a like-for-like macro-F1
    agent_na = VerificationAgent(retriever, nli, agg, k=k, abstain_below=0.0)
    preds_na = [agent_na.verify(c.text).label for c in test]
    out["agent"] = {
        "macro_f1_no_abstention": macro_f1(yt, preds_na, LABELS),
        "accuracy_no_abstention": accuracy(yt, preds_na),
        "macro_f1_with_abstention": macro_f1(yt, preds, LABELS),
        "abstention_rate": float(np.mean(abstained)),
        "accuracy_on_answered": accuracy([yt[i] for i in answered], [preds[i] for i in answered])
        if answered
        else None,
        "mean_iterations": float(np.mean(iters)),
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
    }
    out["feature_time_s"] = feat_time
    return out, agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path pairs")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument(
        "--target-acc",
        type=float,
        default=0.8,
        help="abstention threshold = lowest confidence reaching this val accuracy",
    )
    ap.add_argument("--save", default="stage2", help="model whose aggregator is deployed")
    ap.add_argument("--out", default="benchmarks/results/scifact.json")
    args = ap.parse_args()

    docs = load_corpus()
    by_id = {d.doc_id: d for d in docs}
    retriever = Retriever(docs, "hybrid", cache_dir=ROOT / "data" / "cache")
    train, val = split_train_val(load_claims("train"))
    test = load_claims("dev")
    print(f"train {len(train)}  val {len(val)}  test {len(test)}  corpus {len(docs)}")

    results = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        print(f"== {name}")
        res, agg = run_model(
            name, path, docs, by_id, retriever, (train, val, test), args.k, args.target_acc
        )
        print(json.dumps({k: res[k] for k in ("sentence_nli", "agent")}, indent=2))
        print(
            "retrieved macro-F1",
            round(res["retrieved"]["macro_f1"], 3),
            "oracle",
            round(res["oracle"]["macro_f1"], 3),
        )
        results.append(res)
        if name == args.save:
            agg.save(ROOT / "models" / "aggregator.pkl")
            cfg = {"nli": Path(path).name, "aggregator": "aggregator.pkl", "k": args.k}
            (ROOT / "models" / "veritas.json").write_text(json.dumps(cfg, indent=2))

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
