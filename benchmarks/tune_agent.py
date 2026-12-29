"""Choose when the agent searches again, on the validation split (never on test).

"never" = one search (plain retrieve-and-read); "no_evidence" = search again only if no
sentence entails or contradicts the claim; a number = search again while the calibrated
confidence is below it.

    python benchmarks/tune_agent.py --nli models/nli-stage2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from veritas.agents.verifier import VerificationAgent
from veritas.data import LABELS, load_claims, load_corpus, split_train_val
from veritas.evaluation.metrics import macro_f1
from veritas.models.aggregator import Aggregator
from veritas.models.nli import TransformerNLI
from veritas.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]
GRID = ["never", "no_evidence", 0.5, 0.6, 0.7, 0.8]  # policies / stop_confidence values


def main() -> None:
    import sys

    sys.path.insert(0, str(ROOT / "benchmarks"))
    from run_scifact import CachedNLI

    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default="models/nli-stage2")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--grid", nargs="*", default=GRID)
    args = ap.parse_args()
    docs = load_corpus()
    retriever = Retriever(docs, "hybrid", cache_dir=ROOT / "data" / "cache")
    nli = CachedNLI(TransformerNLI(ROOT / args.nli))
    agg = Aggregator.load(ROOT / "models" / "aggregator.pkl")
    claims = split_train_val(load_claims("train"))[1] if args.split == "val" else load_claims("dev")
    gold = [c.label for c in claims]
    out = {}
    for stop in args.grid:
        try:
            kw = {"search_again": "low_confidence", "stop_confidence": float(stop)}
        except ValueError:
            kw = {"search_again": stop}
        agent = VerificationAgent(retriever, nli, agg, abstain_below=0.0, **kw)
        verdicts = [agent.verify(c.text) for c in claims]
        f1 = macro_f1(gold, [v.label for v in verdicts], LABELS)
        searches = sum(sum(s.action == "search+read" for s in v.trace) for v in verdicts)
        out[stop] = {"macro_f1": f1, "mean_searches": searches / len(claims)}
        print(f"{stop!s:<12} macro-F1 {f1:.3f}  searches/claim {searches / len(claims):.2f}")
    path = ROOT / "benchmarks" / "results" / f"agent_stop_{args.split}.json"
    path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
