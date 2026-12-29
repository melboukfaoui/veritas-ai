"""Datasets: a document corpus, labelled claims, and NLI sentence pairs.

SciFact (Wadden et al., 2020) is the end-to-end benchmark: 5,183 abstracts and claims
labelled SUPPORT / CONTRADICT / NEI with the exact rationale sentences. SNLI and
MultiNLI provide general natural-language-inference pairs for the first training stage.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_INFO"]
NLI_LABELS = ["entailment", "neutral", "contradiction"]  # SNLI/MNLI integer order

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SCIFACT_DIR = DATA_DIR / "raw" / "scifact" / "data"


@dataclass
class Document:
    doc_id: str
    title: str
    sentences: list[str]

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass
class Claim:
    id: int
    text: str
    label: str  # one of LABELS
    evidence: dict[str, list[int]] = field(default_factory=dict)  # doc_id -> rationale ids
    cited_doc_ids: list[str] = field(default_factory=list)


def documents_from_texts(texts: dict[str, str]) -> list[Document]:
    """Build a corpus from raw strings (used by the API and the demo)."""
    from .text import split_sentences

    return [Document(doc_id=k, title="", sentences=split_sentences(v)) for k, v in texts.items()]


def load_corpus(path: Path = SCIFACT_DIR / "corpus.jsonl") -> list[Document]:
    docs = []
    for line in path.open():
        d = json.loads(line)
        docs.append(Document(str(d["doc_id"]), d["title"], [s.strip() for s in d["abstract"]]))
    return docs


_SCIFACT_LABEL = {"SUPPORT": "SUPPORTED", "CONTRADICT": "CONTRADICTED"}


def load_claims(split: str) -> list[Claim]:
    """SciFact claims. The official test split has no labels, so `dev` is our test set."""
    claims = []
    for line in (SCIFACT_DIR / f"claims_{split}.jsonl").open():
        d = json.loads(line)
        evidence: dict[str, list[int]] = {}
        labels = set()
        for doc_id, sets in d["evidence"].items():
            for s in sets:
                labels.add(s["label"])
                evidence.setdefault(doc_id, []).extend(s["sentences"])
        if not labels:
            label = "NOT_ENOUGH_INFO"
        else:  # a handful of claims mix labels across docs; take the majority
            counts = [s["label"] for sets in d["evidence"].values() for s in sets]
            label = _SCIFACT_LABEL[max(set(counts), key=counts.count)]
        claims.append(
            Claim(d["id"], d["claim"], label, evidence, [str(x) for x in d["cited_doc_ids"]])
        )
    return claims


def split_train_val(claims: list[Claim], val_frac: float = 0.2, seed: int = 0):
    """Hold out part of SciFact train for calibration and threshold tuning."""
    rng = random.Random(seed)
    shuffled = claims[:]
    rng.shuffle(shuffled)
    n_val = int(len(shuffled) * val_frac)
    return shuffled[n_val:], shuffled[:n_val]


def load_nli_pairs(n_snli: int, n_mnli: int, seed: int = 0):
    """(premise, hypothesis, label) triples from SNLI + MultiNLI, labels in NLI_LABELS order."""
    from datasets import load_dataset

    out = []
    for name, split, n in [
        ("stanfordnlp/snli", "train", n_snli),
        ("nyu-mll/multi_nli", "train", n_mnli),
    ]:
        if n <= 0:
            continue
        ds = load_dataset(name, split=split).filter(lambda x: x["label"] in (0, 1, 2))
        ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
        out += list(zip(ds["premise"], ds["hypothesis"], ds["label"], strict=True))
    return out


def load_nli_eval(name: str = "snli", n: int = 5000):
    from datasets import load_dataset

    if name == "snli":
        ds = load_dataset("stanfordnlp/snli", split="test")
    else:
        ds = load_dataset("nyu-mll/multi_nli", split="validation_matched")
    ds = ds.filter(lambda x: x["label"] in (0, 1, 2)).select(range(n))
    return list(zip(ds["premise"], ds["hypothesis"], ds["label"], strict=True))


def scifact_sentence_pairs(claims: list[Claim], docs: dict[str, Document], seed: int = 0):
    """Claim-vs-sentence NLI pairs from SciFact rationales.

    Rationale sentences of SUPPORT claims -> entailment, of CONTRADICT -> contradiction.
    Other sentences of the cited abstracts -> neutral (sampled, to keep classes balanced).
    """
    rng = random.Random(seed)
    pairs = []
    to_nli = {"SUPPORTED": 0, "CONTRADICTED": 2}
    for c in claims:
        for doc_id in c.cited_doc_ids:
            doc = docs.get(doc_id)
            if doc is None:
                continue
            rationale = set(c.evidence.get(doc_id, []))
            others = [i for i in range(len(doc.sentences)) if i not in rationale]
            for i in rationale:
                pairs.append((doc.sentences[i], c.text, to_nli[c.label]))
            for i in rng.sample(others, min(2, len(others))):
                pairs.append((doc.sentences[i], c.text, 1))
    rng.shuffle(pairs)
    return pairs
