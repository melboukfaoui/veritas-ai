"""The verification agent: decides how much evidence to gather and which tool to use.

Loop (bounded by `max_iters`):
  1. search      - hybrid retrieval with the claim as query
  2. read        - score every sentence of the new documents against the claim (NLI)
  3. decide      - aggregate all evidence so far into calibrated probabilities
  4. if not confident enough: reformulate the query and search again
       iteration 2: keyword query (stopwords removed, numbers kept)
       iteration 3: pseudo-relevance feedback (the strongest evidence sentence so far)
Then: if the claim is a percentage-change claim, call the calculator tool on the evidence.
Finally: abstain (NOT_ENOUGH_INFO) if calibrated confidence is below the threshold.
Every action is recorded in `trace`, so each verdict can be audited.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from ..data import LABELS, Document
from ..models.aggregator import Aggregator, claim_features
from ..models.nli import NLIModel
from ..retrieval.hybrid import Retriever
from ..text import tokenize
from .tools import calculator


@dataclass
class Evidence:
    doc_id: str
    sentence_index: int
    text: str
    relation: str  # "supports" or "contradicts"
    score: float


@dataclass
class Step:
    action: str
    detail: str
    new_docs: list[str] = field(default_factory=list)
    confidence: float | None = None


@dataclass
class Verdict:
    claim: str
    label: str
    confidence: float
    probabilities: dict[str, float]
    evidence: list[Evidence]
    trace: list[Step]
    abstained: bool = False
    decided_by: str = "nli"  # "nli" or "calculator"
    calculation: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class VerificationAgent:
    def __init__(
        self,
        retriever: Retriever,
        nli: NLIModel,
        aggregator: Aggregator,
        k: int = 3,
        max_iters: int = 3,
        stop_confidence: float = 0.8,
        use_calculator: bool = True,
        abstain_below: float | None = None,
        search_again: str = "no_evidence",
    ) -> None:
        self.retriever, self.nli, self.agg = retriever, nli, aggregator
        self.k, self.max_iters, self.stop_confidence = k, max_iters, stop_confidence
        self.use_calculator = use_calculator
        # when to search again: "low_confidence" (calibrated confidence < stop_confidence),
        # "no_evidence" (no sentence entails or contradicts the claim with p >= 0.5), "never"
        if search_again not in ("low_confidence", "no_evidence", "never"):
            raise ValueError(f"unknown search_again: {search_again}")
        self.search_again = search_again
        self.abstain_below = aggregator.abstain_below if abstain_below is None else abstain_below

    @property
    def docs(self) -> list[Document]:
        return self.retriever.docs

    def _new_docs(self, query: str, seen: set[int]) -> list[int]:
        hits = self.retriever.search(query, k=self.k + len(seen))
        return [i for i, _ in hits if i not in seen][: self.k]

    def _done(self, conf: float, probs: np.ndarray) -> bool:
        if self.search_again == "never":
            return True
        if self.search_again == "no_evidence":
            return bool(len(probs)) and float(np.maximum(probs[:, 0], probs[:, 2]).max()) >= 0.5
        return conf >= self.stop_confidence

    def verify(self, claim: str, abstain_below: float | None = None) -> Verdict:
        abstain_below = self.abstain_below if abstain_below is None else abstain_below
        trace: list[Step] = []
        seen: list[int] = []
        rows: list[tuple[int, int]] = []  # (doc index, sentence index)
        probs = np.zeros((0, 3), dtype=np.float32)
        claim_probs = np.full(len(LABELS), 1 / len(LABELS))

        reason = (
            "no sentence supports or contradicts the claim yet"
            if self.search_again == "no_evidence"
            else "confidence low"
        )
        for it in range(self.max_iters):
            if it == 0:
                query, why = claim, "search with the claim"
            elif it == 1:
                query = " ".join(tokenize(claim))
                why = f"{reason}: search again with a keyword query"
            else:
                best = int(np.argmax(np.maximum(probs[:, 0], probs[:, 2]))) if len(rows) else None
                d, s = rows[best] if best is not None else (None, None)
                query = claim + " " + self.docs[d].sentences[s] if d is not None else claim
                why = f"{reason}: search with the strongest evidence so far"
            new = self._new_docs(query, set(seen))
            if it > 0 and not new:
                trace.append(Step("stop", "no new documents to read"))
                break
            seen += new
            pairs = [(i, j) for i in new for j in range(len(self.docs[i].sentences))]
            if pairs:
                p = self.nli.predict_proba(
                    [self.docs[i].sentences[j] for i, j in pairs], [claim] * len(pairs)
                )
                rows += pairs
                probs = np.vstack([probs, p])
            if rows:
                ranks = [seen.index(i) for i, _ in rows]
                claim_probs = self.agg.predict_proba(claim_features(probs, ranks)[None, :])[0]
            conf = float(claim_probs.max())
            trace.append(Step("search+read", why, [self.docs[i].doc_id for i in new], conf))
            if self._done(conf, probs):
                break

        if not rows:  # nothing retrieved at all: there is no evidence to judge with
            claim_probs = np.array([1.0 if lab == "NOT_ENOUGH_INFO" else 0.0 for lab in LABELS])

        label = LABELS[int(claim_probs.argmax())]
        confidence = float(claim_probs.max())
        decided_by, calc_text, abstained = "nli", None, False

        # Evidence: the sentences that most strongly support or contradict the claim.
        order = np.argsort(-np.maximum(probs[:, 0], probs[:, 2])) if len(rows) else []
        evidence = []
        for r in order[:3]:
            e, c = float(probs[r, 0]), float(probs[r, 2])
            if max(e, c) < 0.5:
                break
            d, s = rows[r]
            evidence.append(
                Evidence(
                    self.docs[d].doc_id,
                    s,
                    self.docs[d].sentences[s],
                    "supports" if e >= c else "contradicts",
                    max(e, c),
                )
            )

        if self.use_calculator:
            sentences = [self.docs[d].sentences[s] for d, s in rows]
            calc = calculator(claim, sentences)
            if calc is not None:
                trace.append(Step("calculator", calc.explanation))
                label, confidence, decided_by, calc_text = (
                    calc.verdict,
                    1.0,
                    "calculator",
                    calc.explanation,
                )
                claim_probs = np.array([1.0 if lab == label else 0.0 for lab in LABELS])
                evidence = [
                    Evidence(
                        self.docs[rows[i][0]].doc_id,
                        rows[i][1],
                        sentences[i],
                        "supports" if label == "SUPPORTED" else "contradicts",
                        1.0,
                    )
                    for i in calc.evidence
                ]

        if decided_by == "nli" and confidence < abstain_below:
            trace.append(Step("abstain", f"confidence {confidence:.2f} < {abstain_below:.2f}"))
            label, abstained = "NOT_ENOUGH_INFO", True

        return Verdict(
            claim=claim,
            label=label,
            confidence=confidence,
            probabilities={lab: float(p) for lab, p in zip(LABELS, claim_probs, strict=True)},
            evidence=evidence if label != "NOT_ENOUGH_INFO" else [],
            trace=trace,
            abstained=abstained,
            decided_by=decided_by,
            calculation=calc_text,
        )
