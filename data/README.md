# Data

Nothing here is committed. `make data` fetches everything.

| Dataset | Used for | Source |
|---|---|---|
| SNLI (570k pairs) | stage-1 NLI fine-tuning, NLI eval | `stanfordnlp/snli` on the HF Hub |
| MultiNLI (433k pairs) | stage-1 NLI fine-tuning, NLI eval (matched dev) | `nyu-mll/multi_nli` on the HF Hub |
| SciFact (1,409 claims, 5,183 abstracts) | stage-2 fine-tuning, retrieval + end-to-end evaluation | [allenai/scifact](https://github.com/allenai/scifact) release tarball |

Why SciFact and not FEVER: FEVER's evidence is a 5.4M-page Wikipedia dump, which makes
end-to-end retrieval experiments slow to reproduce on a laptop. SciFact has the same
three labels (SUPPORT / CONTRADICT / NOT ENOUGH INFO), gold rationale sentences and a
corpus small enough to index in a minute, and its claims are harder (scientific language,
little lexical overlap). Its official test labels are hidden, so the **dev split is our
test set**; calibration and thresholds are fitted on a held-out 20% of train.

Layout after download:

```
data/raw/scifact/data/{corpus,claims_train,claims_dev}.jsonl
data/hf/            # Hugging Face cache (SNLI, MultiNLI, model weights)
data/cache/         # dense embeddings of the corpus
```
