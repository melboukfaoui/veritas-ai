# Veritas

[![CI](https://github.com/melboukfaoui/veritas-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/melboukfaoui/veritas-ai/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Evidence-grounded claim verification.** Give Veritas a claim and some documents. It
answers **Supported**, **Contradicted** or **Not enough information**, and it also gives you
the sentences behind the answer, a calibrated confidence and a trace of every step it took.
If the evidence is weak, it searches again. If the claim is about arithmetic, it computes the
answer instead of guessing. If it is still unsure, it **abstains** instead of making something up.

```bash
curl -s localhost:8000/verify -H 'content-type: application/json' -d '{
  "claim": "The company increased its revenue by 25% in 2025.",
  "documents": {"A": "2024 revenue was $100 million.",
                "B": "2025 revenue was $110 million."}
}'
```

```jsonc
{
  "label": "CONTRADICTED",
  "confidence": 1.0,
  "decided_by": "calculator",
  "calculation": "(110,000,000 - 100,000,000) / 100,000,000 = +10.0% from 2024 to 2025; claim says +25.0%",
  "sources": ["B", "A"],
  "evidence": [{"doc_id": "B", "sentence_index": 0, "text": "2025 revenue was $110 million.", "relation": "contradicts"},
               {"doc_id": "A", "sentence_index": 0, "text": "2024 revenue was $100 million.", "relation": "contradicts"}],
  "trace": [{"action": "search+read", "detail": "search with the claim", "new_docs": ["B", "A"], "confidence": 0.83},
            {"action": "stop", "detail": "no new documents to read"},
            {"action": "calculator", "detail": "(110,000,000 - 100,000,000) / 100,000,000 = +10.0% ..."}],
  "abstained": false,
  "latency_ms": 19.4
}
```

<p align="center"><img src="docs/demo.jpg" width="640" alt="Streamlit demo"></p>

## Why

Language models state things fluently whether or not they are true. Many products need the
opposite behaviour: every answer tied to a source, a confidence you can act on, and
"I don't know" when the evidence isn't there. Veritas is a small system built around that
contract, and it is measured end to end on a public benchmark.

## How it works

```
 claim ──► Retriever ──► NLI reader ──► Aggregator ──► calibrated verdict ──► abstain?
           BM25 + dense   DistilBERT     claim-level     temperature            │
           fused by RRF   per sentence   logistic reg.   scaling                ▼
              ▲                               │                      label + evidence
              └── not confident: reformulate ─┘                      + sources + trace
                  (keywords, then best evidence)     numeric claim ──► calculator tool
```

| Component | What it does | Code |
|---|---|---|
| **BM25** | Inverted index written from scratch (k1 = 1.2, b = 0.75) | [`retrieval/bm25.py`](src/veritas/retrieval/bm25.py) |
| **Dense retrieval** | `all-MiniLM-L6-v2` bi-encoder, exact cosine search, embeddings cached | [`retrieval/dense.py`](src/veritas/retrieval/dense.py) |
| **Hybrid** | Reciprocal-rank fusion (k = 60) of the two rankings | [`retrieval/hybrid.py`](src/veritas/retrieval/hybrid.py) |
| **NLI reader** | DistilBERT fine-tuned in two stages: 200k SNLI + MultiNLI pairs, then 2.3k SciFact claim–sentence pairs (domain adaptation) | [`models/train.py`](src/veritas/models/train.py) |
| **Aggregator** | Turns hundreds of sentence scores into one verdict: logistic regression over 9 summary features (strongest entailment and contradiction, how many sentences agree, rank of the best document, ...) | [`models/aggregator.py`](src/veritas/models/aggregator.py) |
| **Calibration** | Temperature scaling fitted on held-out claims; ECE, Brier, reliability and risk–coverage | [`evaluation/calibration.py`](src/veritas/evaluation/calibration.py) |
| **Agent** | Bounded loop (≤ 3 searches): it stops as soon as it is confident and otherwise reformulates the query. It calls the calculator on percentage-change claims and abstains below a threshold chosen on validation data. Every step is recorded. | [`agents/verifier.py`](src/veritas/agents/verifier.py) |
| **Calculator tool** | Parses "X rose by N% in YEAR" claims, extracts (year, amount) facts from the evidence and compares the real change with the claimed one | [`agents/tools.py`](src/veritas/agents/tools.py) |
| **API / demo** | FastAPI `POST /verify` with typed request and response, plus a Streamlit UI | [`api/main.py`](src/veritas/api/main.py), [`demo/app.py`](demo/app.py) |

## Results

All numbers come from `make benchmark` on an Apple M5 laptop. Full tables are in
[`benchmarks/results/RESULTS.md`](benchmarks/results/RESULTS.md).

**Data.** NLI training uses SNLI and MultiNLI. End-to-end evaluation uses
[SciFact](https://github.com/allenai/scifact): 1,409 scientific claims and 5,183 abstracts
with gold rationale sentences. I chose SciFact over FEVER because FEVER needs a 5.4M-page
Wikipedia dump (see [data/README.md](data/README.md)). SciFact's test labels are hidden, so
**its dev split (300 claims) is the test set**. Calibration and thresholds are fitted on 20%
of train, and nothing is tuned on dev.

### 1. Retrieval: hybrid search beats either retriever alone

Recall@k of the abstracts that hold the gold evidence, on the 188 dev claims that have any:

| retriever | R@1 | R@3 | R@10 | p50 latency |
|---|---|---|---|---|
| BM25 | 0.707 | 0.818 | 0.920 | 1.7 ms |
| Dense (MiniLM) | 0.605 | 0.804 | 0.912 | 16.8 ms |
| **Hybrid (RRF)** | **0.707** | **0.853** | **0.939** | 20.3 ms |

### 2. Verification: the fine-tuned transformer and domain adaptation matter most

Macro-F1 over the three labels on the 300 test claims. Each row changes only the NLI model;
retrieval, aggregator and calibration stay the same:

| NLI reader | SNLI acc | MNLI acc | sentence-level macro-F1 | **claim macro-F1** | with oracle documents |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.640 | 0.518 | 0.335 | 0.356 | 0.393 |
| DistilBERT, SNLI + MNLI | **0.846** | **0.766** | 0.456 | 0.453 | 0.518 |
| **DistilBERT, + SciFact (stage 2)** | 0.800 | 0.733 | **0.641** | **0.614** | **0.654** |

* Stage-2 fine-tuning on just 2.3k in-domain sentence pairs adds +0.16 claim macro-F1. It
  costs 4.6 points of SNLI accuracy (some forgetting), which is a good trade for this task.
* Using the gold documents instead of retrieved ones adds only +0.04, so retrieval is no
  longer the bottleneck: the reader is.
* Per class (stage 2): Supported F1 0.67, Not-enough-info 0.64, Contradicted 0.54.
  Contradictions are the hardest, as they are in the SciFact paper.

### 3. The agent: searching again did not help here (a negative result)

The agent can search again when the first pass looks weak. I chose *when* it searches
again on the validation split, then report the test split:

| search again when... | searches / claim | val macro-F1 | test macro-F1 |
|---|---|---|---|
| never (single retrieve-and-read) | 1.00 | 0.608 | **0.614** |
| **no sentence entails or contradicts (default)** | 1.34 | **0.614** | 0.611 |
| calibrated confidence < 0.5 | 1.48 | 0.585 | 0.591 |
| calibrated confidence < 0.8 | 2.88 | 0.584 | 0.596 |

On SciFact the first search already finds the right abstract 85% of the time, so extra
documents mostly add distractors. Re-searching only when nothing relevant was found keeps
the cost low (+34% searches) and ties the single-search baseline. Searching whenever
confidence is low makes results slightly worse. I kept the cheap policy as the default
because it helps with ad-hoc document sets where the first query misses. On SciFact it
gives no gain, and the table says so.

### 4. Calibration and abstention

* Temperature scaling (T fitted on validation) lowers the stage-2 model's expected
  calibration error from **0.112 to 0.083** (Brier 0.543).
* Risk–coverage on test: answering everything is 62.7% accurate; keeping only the 50% of
  claims with confidence ≥ 0.6 gives **70.7%**. Confidence carries real signal, but it is
  noisy above 0.7 (only a few dozen claims are that confident).
* The default threshold (0.70, the lowest one that reaches 80% accuracy on validation)
  abstains on 77% of test claims and is 68% accurate on the rest. That is conservative,
  and it falls short of its validation target. Callers can set `min_confidence` per request
  (0 = never abstain).

### 5. The calculator tool: NLI cannot do arithmetic

300 synthetic percentage-change claims (true / wrong size / wrong direction). The facts are
split across two documents, and the set includes distractors: the same metric for a rival
company and another metric for the same company. Phrasings and number formats vary
("rose", "fell by 12 percent", "$1.25 billion", "4,310 employees").

| system | accuracy | true claims | wrong size | wrong direction |
|---|---|---|---|---|
| NLI only (stage 2) | 0.243 | 0.08 | 0.32 | 0.33 |
| **NLI + calculator** | **1.000** | 1.00 | 1.00 | 1.00 |

The transformer nearly never confirms a correct percentage: it has no way to compute
110/100. The 100% is for claims in the formats the parser supports, and the set was
generated from templates. It shows that routing arithmetic to a tool works. It is not an
estimate of accuracy on real financial text (see Limits).

### Cost

Everything runs locally: no API calls, so $0 per claim. Median latency is 0.28 s per claim
on the full 5k-document corpus (p95 0.86 s) on an M5 laptop, and ~20 ms for a few ad-hoc
documents. Training takes about 1 hour (stage 1) plus 3 minutes (stage 2).

## Quick start

```bash
make install      # venv + package with ML and dev extras
make data         # SciFact (~20 MB); SNLI / MultiNLI download on first use
make train        # TF-IDF baseline + DistilBERT stage 1 and 2 (~1 h on an M-series Mac)
make benchmark    # every number in this README
make api          # uvicorn on :8000, then try the curl above
make demo         # Streamlit UI
make test         # 16 tests, no GPU or downloads needed
```

From Python:

```python
from veritas.pipeline import Veritas

v = Veritas.load("models")                       # SciFact corpus + trained models
print(v.verify("Vitamin D supplementation reduces fracture risk.").label)
print(v.verify_against("Revenue rose 25% in 2025.",
                       {"A": "2024 revenue was $100 million.",
                        "B": "2025 revenue was $110 million."}).to_dict())
```

Docker (after `make train`): `docker build -t veritas . && docker run -p 8000:8000 veritas`.

## Repository layout

```
src/veritas/
  data.py              SciFact / SNLI / MultiNLI loaders, claim–sentence pair builder
  retrieval/           bm25.py · dense.py · hybrid.py (RRF)
  models/              nli.py (TF-IDF baseline, transformer wrapper) · train.py · aggregator.py
  agents/              verifier.py (the loop) · tools.py (calculator)
  evaluation/          metrics.py · calibration.py
  pipeline.py          Veritas: loads everything, verify() / verify_against()
  api/main.py          FastAPI
benchmarks/            run_retrieval.py · run_scifact.py · run_numeric.py · make_report.py
configs/model.yaml     settings behind the reported numbers
tests/                 unit + agent + API tests (stand-in NLI model, runs in CI in seconds)
demo/app.py            Streamlit
```

## Limits and what I would do next

* **Accuracy is moderate.** 0.61 macro-F1 with a 66M-parameter model. The SciFact
  leaderboard is higher with larger readers (RoBERTa-large, T5), and a rationale-selection
  stage before the label decision would help as well. The obvious next step is to swap in
  a bigger reader; the rest of the pipeline does not change.
* **No LLM baseline yet.** The brief compares against a general-purpose LLM. That needs an
  API key and a budget, and an untested comparison would be worse than none.
* **The calculator covers one claim shape**: percentage change between years, with
  amounts written as numbers. Ratios, averages, units and fiscal-year phrasing are not
  parsed, and when parsing fails the claim goes back to NLI.
* **The dense index is brute-force cosine.** That is right for 5k documents. At millions
  of documents you would want FAISS / HNSW.
* **Abstention is conservative.** The confidence signal is real but noisy, so the default
  threshold trades a lot of coverage for a modest gain in accuracy.
* **Single-split evaluation.** 300 test claims, so differences under ~0.02 macro-F1 (like
  the agent policies) are within noise.

## Reproducing

`make install data train benchmark` reproduces every number above. Seeds are fixed, but
GPU kernels are not fully deterministic, so the third decimal can move. Settings are listed
in [`configs/model.yaml`](configs/model.yaml) and raw outputs are in
[`benchmarks/results/`](benchmarks/results/).

## License

MIT
