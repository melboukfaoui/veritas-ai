"""Retrieval quality on SciFact dev: Recall@k of the abstracts that hold the gold evidence.

python benchmarks/run_retrieval.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from veritas.data import load_claims, load_corpus
from veritas.evaluation.metrics import recall_at_k
from veritas.retrieval.dense import DenseIndex
from veritas.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]
KS = [1, 3, 5, 10, 20]


def main() -> None:
    docs = load_corpus()
    claims = [c for c in load_claims("dev") if c.evidence]  # claims with gold evidence
    relevant = [list(c.evidence) for c in claims]
    texts = [f"{d.title}. {d.text}" for d in docs]
    dense = DenseIndex(texts, cache_dir=ROOT / "data" / "cache")

    results = {"n_claims": len(claims), "n_docs": len(docs), "modes": {}}
    for mode in ["bm25", "dense", "hybrid"]:
        r = Retriever(docs, mode, dense=dense if mode != "bm25" else None)
        lat, ranked = [], []
        for c in claims:
            t = time.perf_counter()
            hits = r.search(c.text, k=max(KS))
            lat.append(time.perf_counter() - t)
            ranked.append([docs[i].doc_id for i, _ in hits])
        res = {f"recall@{k}": recall_at_k([x[:k] for x in ranked], relevant) for k in KS}
        res["latency_ms_p50"] = 1000 * float(np.percentile(lat, 50))
        results["modes"][mode] = res
        print(mode, {k: round(v, 3) for k, v in res.items()})

    out = ROOT / "benchmarks" / "results" / "retrieval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
