"""Numeric claims: does the calculator tool fix what NLI cannot do?

A synthetic but adversarial set: each claim states a percentage change between two years;
the facts are split across two documents, and the corpus also contains distractors that
mention the same metric for a different organisation or a different metric for the same one.
Labels: the stated change is right (SUPPORTED), wrong in size or wrong in direction
(CONTRADICTED). We compare the agent with and without the calculator.

    python benchmarks/run_numeric.py --nli models/nli-stage2
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from veritas.agents.verifier import VerificationAgent
from veritas.data import documents_from_texts
from veritas.evaluation.metrics import accuracy, macro_f1
from veritas.models.aggregator import Aggregator
from veritas.models.nli import TfidfNLI, TransformerNLI
from veritas.retrieval.hybrid import Retriever

ROOT = Path(__file__).resolve().parents[1]
ORGS = [
    "Acme Corp",
    "Northwind",
    "Globex",
    "Initech",
    "Umbrella Labs",
    "Stark Industries",
    "Wayne Foods",
    "Hooli",
    "Vandelay Imports",
    "Soylent Energy",
]
METRICS = [
    ("revenue", "${v} million"),
    ("net income", "${v} million"),
    ("active users", "{v} million"),
    ("headcount", "{v:,} employees"),
    ("annual downloads", "{v} million"),
    ("operating costs", "${v} million"),
]


UP = ["increased", "grew", "rose", "jumped", "climbed"]
DOWN = ["decreased", "fell", "dropped", "declined", "shrank"]
BASE_TEMPLATES = [
    "In {y}, {org} reported {metric} of {val}.",
    "{org} closed {y} with {metric} of {val}.",
    "{org}'s {metric} stood at {val} at the end of {y}.",
]
TARGET_TEMPLATES = [
    "{org}'s {metric} reached {val} in {y}, according to its annual report.",
    "For fiscal {y}, {org} disclosed {metric} of {val}.",
    "By {y}, {metric} at {org} was {val}.",
]


def fmt_value(metric_fmt: str, v: float, rng: random.Random) -> str:
    if "employees" in metric_fmt:
        return f"{int(v):,} employees"
    money = metric_fmt.startswith("$")
    if v >= 1000 and rng.random() < 0.5:
        out = f"{v / 1000:.2f} billion"
    else:
        out = f"{v:g} million"
    return ("$" if money else "") + out


def make_case(rng: random.Random, kind: str) -> tuple[str, dict[str, str], str]:
    org, rival = rng.sample(ORGS, 2)
    (metric, fmt), (other_metric, other_fmt) = rng.sample(METRICS, 2)
    y0 = rng.randint(2015, 2024)
    y1 = y0 + 1
    if "employees" in fmt:
        v0 = rng.randint(40, 4000) * 10
    else:
        v0 = rng.choice([rng.randint(40, 400), rng.randint(100, 900) * 10])
    actual = rng.choice([-30, -20, -15, -10, -5, 5, 8, 10, 12, 15, 20, 25, 40, 50])
    v1 = round(v0 * (1 + actual / 100), 1 if v0 < 1000 else -1)
    v0f, v1f = fmt_value(fmt, v0, rng), fmt_value(fmt, v1, rng)
    # the change implied by the numbers as written (after rounding to the shown precision)
    from veritas.agents.tools import _amounts_by_year

    p0, p1 = _amounts_by_year(f"{y0} {v0f}"), _amounts_by_year(f"{y1} {v1f}")
    if not p0 or not p1:  # e.g. "$2015 million" reads as a year; draw another case
        return make_case(rng, kind)
    a0, a1 = p0[0][1], p1[0][1]
    actual = 100 * (a1 - a0) / a0
    if kind == "true":
        stated, label = actual, "SUPPORTED"
    elif kind == "wrong_size":
        stated = actual + rng.choice([-1, 1]) * rng.choice([5, 10, 15, 25])
        if stated * actual <= 0:
            stated = actual * 2
        label = "CONTRADICTED"
    else:  # wrong direction
        stated, label = -actual, "CONTRADICTED"
    verb = rng.choice(UP if stated > 0 else DOWN)
    pct = f"{abs(stated):.1f}" if kind == "true" else f"{abs(stated):.0f}"
    unit = rng.choice(["%", " percent"])
    claim = rng.choice(
        [
            f"{org}'s {metric} {verb} by {pct}{unit} from {y0} to {y1}.",
            f"Between {y0} and {y1}, {org}'s {metric} {verb} by {pct}{unit}.",
            f"In {y1}, {metric} at {org} {verb} by {pct}{unit} compared with {y0}.",
        ]
    )
    other_v = rng.randint(40, 400)
    docs = {
        "A": rng.choice(BASE_TEMPLATES).format(y=y0, org=org, metric=metric, val=v0f),
        "B": rng.choice(TARGET_TEMPLATES).format(y=y1, org=org, metric=metric, val=v1f),
        "C": f"{rival} reported {metric} of {fmt_value(fmt, other_v, rng)} in {y0} and "
        f"{fmt_value(fmt, round(other_v * 1.3), rng)} in {y1}.",
        "D": f"In {y1}, {org}'s {other_metric} was "
        f"{fmt_value(other_fmt, rng.randint(40, 400) * 10, rng)}.",
    }
    return claim, docs, label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli", default="models/nli-stage2")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", default="benchmarks/results/numeric.json")
    args = ap.parse_args()

    rng = random.Random(0)
    kinds = ["true", "wrong_size", "wrong_direction"]
    case_kinds = [kinds[i % 3] for i in range(args.n)]
    cases = [make_case(rng, k) for k in case_kinds]
    p = ROOT / args.nli
    nli = TfidfNLI.load(p) if p.suffix == ".pkl" else TransformerNLI(p)
    agg = Aggregator.load(ROOT / "models" / "aggregator.pkl")

    results, examples = {}, []
    for use_calc in (False, True):
        preds = []
        for claim, docs, gold in cases:
            r = Retriever(documents_from_texts(docs), "bm25")
            v = VerificationAgent(
                r, nli, agg, k=4, max_iters=1, use_calculator=use_calc, abstain_below=0.0
            ).verify(claim)
            preds.append(v.label)
            if use_calc and len(examples) < 3:
                examples.append(
                    {
                        "claim": claim,
                        "docs": docs,
                        "gold": gold,
                        "pred": v.label,
                        "calculation": v.calculation,
                    }
                )
        gold = [c[2] for c in cases]
        name = "nli+calculator" if use_calc else "nli_only"
        results[name] = {
            "accuracy": accuracy(gold, preds),
            "macro_f1": macro_f1(gold, preds, ["SUPPORTED", "CONTRADICTED"]),
            "by_kind": {
                k: accuracy(
                    [g for g, kk in zip(gold, case_kinds, strict=True) if kk == k],
                    [pr for pr, kk in zip(preds, case_kinds, strict=True) if kk == k],
                )
                for k in kinds
            },
        }
        print(name, json.dumps(results[name]))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": args.n, "results": results, "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
