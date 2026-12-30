"""Fine-tune DistilBERT for NLI with PyTorch, in two stages.

stage 1 (general NLI):  SNLI + MultiNLI subsets, starting from distilbert-base-uncased
stage 2 (domain):       SciFact claim-vs-sentence pairs, starting from the stage-1 model

  python -m veritas.models.train --stage 1 --out models/nli-stage1
  python -m veritas.models.train --stage 2 --init models/nli-stage1 --out models/nli-stage2
  python -m veritas.models.train --tfidf --out models/tfidf.pkl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from ..data import (
    load_claims,
    load_corpus,
    load_nli_eval,
    load_nli_pairs,
    scifact_sentence_pairs,
    split_train_val,
)
from ..evaluation.metrics import accuracy, macro_f1
from .nli import TfidfNLI, TransformerNLI, best_device


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def finetune(
    pairs: list[tuple[str, str, int]],
    init: str,
    out: Path,
    epochs: int = 1,
    lr: float = 3e-5,
    batch: int = 32,
    max_len: int = 128,
    warmup: float = 0.06,
    seed: int = 0,
) -> dict:
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    set_seed(seed)
    device = best_device()
    tok = AutoTokenizer.from_pretrained(init)
    model = AutoModelForSequenceClassification.from_pretrained(
        init,
        num_labels=3,
        id2label={0: "entailment", 1: "neutral", 2: "contradiction"},
        label2id={"entailment": 0, "neutral": 1, "contradiction": 2},
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(pairs) / batch)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    rng = random.Random(seed)
    model.train()
    start, step, losses = time.time(), 0, []
    for _ in range(epochs):
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            p, h, y = zip(*(pairs[j] for j in idx), strict=True)
            enc = tok(
                list(p),
                list(h),
                truncation=True,
                max_length=max_len,
                padding=True,
                return_tensors="pt",
            ).to(device)
            loss = model(**enc, labels=torch.tensor(y, device=device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 200 == 0 or step == steps:
                print(
                    f"  step {step}/{steps}  loss {np.mean(losses[-200:]):.4f}  "
                    f"{time.time() - start:.0f}s",
                    flush=True,
                )
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)
    return {
        "steps": steps,
        "train_seconds": round(time.time() - start, 1),
        "device": device,
        "final_loss": float(np.mean(losses[-200:])),
    }


def evaluate_nli(model, pairs) -> dict:
    p, h, y = zip(*pairs, strict=True)
    pred = model.predict_proba(list(p), list(h)).argmax(1)
    return {
        "accuracy": accuracy(list(y), pred.tolist()),
        "macro_f1": macro_f1(list(y), pred.tolist()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--tfidf", action="store_true")
    ap.add_argument("--init", default="distilbert-base-uncased")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-snli", type=int, default=100_000)
    ap.add_argument("--n-mnli", type=int, default=100_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    args = ap.parse_args()
    out = Path(args.out)
    report: dict = {"args": vars(args)}

    if args.tfidf:
        pairs = load_nli_pairs(args.n_snli, args.n_mnli)
        p, h, y = zip(*pairs, strict=True)
        model = TfidfNLI().fit(list(p), list(h), list(y))
        model.save(out)
    elif args.stage == 1:
        pairs = load_nli_pairs(args.n_snli, args.n_mnli)
        report["train"] = finetune(pairs, args.init, out, epochs=args.epochs, lr=args.lr)
        model = TransformerNLI(out)
    else:
        docs = {d.doc_id: d for d in load_corpus()}
        train_claims, _ = split_train_val(load_claims("train"))
        pairs = scifact_sentence_pairs(train_claims, docs)
        report["n_pairs"] = len(pairs)
        report["train"] = finetune(pairs, args.init, out, epochs=args.epochs, lr=args.lr)
        model = TransformerNLI(out)

    report["n_train_pairs"] = len(pairs)
    report["snli_test"] = evaluate_nli(model, load_nli_eval("snli"))
    report["mnli_matched"] = evaluate_nli(model, load_nli_eval("mnli"))
    print(json.dumps(report, indent=2))
    meta = out.with_suffix(".json") if out.suffix else out / "train_report.json"
    meta.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
