"""Veritas: the end-to-end system behind the API.

v = Veritas.load("models")                     # SciFact corpus, trained models
v.verify("Vitamin D reduces fracture risk.")
v.verify_against(claim, {"A": "...", "B": "..."})   # your own documents
"""

from __future__ import annotations

import json
from pathlib import Path

from .agents.verifier import Verdict, VerificationAgent
from .data import Document, documents_from_texts, load_corpus
from .models.aggregator import Aggregator
from .models.nli import TfidfNLI, TransformerNLI
from .retrieval.hybrid import Retriever

DEFAULT_CONFIG = {
    "nli": "nli-stage2",  # directory (transformer) or .pkl (TF-IDF), relative to model dir
    "aggregator": "aggregator.pkl",
    "retrieval": "hybrid",
    "k": 3,
    "max_iters": 3,
    "stop_confidence": 0.8,
    "search_again": "no_evidence",  # chosen on validation, see benchmarks/tune_agent.py
}


class Veritas:
    def __init__(
        self,
        nli,
        aggregator: Aggregator,
        docs: list[Document] | None = None,
        config: dict | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.nli, self.aggregator = nli, aggregator
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        self.cache_dir = cache_dir
        self._encoder = None
        self.corpus_agent = self._agent(docs) if docs else None

    @classmethod
    def load(cls, model_dir: str | Path = "models", with_corpus: bool = True) -> Veritas:
        model_dir = Path(model_dir)
        cfg_path = model_dir / "veritas.json"
        config = {
            **DEFAULT_CONFIG,
            **(json.loads(cfg_path.read_text()) if cfg_path.exists() else {}),
        }
        nli_path = model_dir / config["nli"]
        nli = TfidfNLI.load(nli_path) if nli_path.suffix == ".pkl" else TransformerNLI(nli_path)
        agg = Aggregator.load(model_dir / config["aggregator"])
        docs = load_corpus() if with_corpus else None
        cache = model_dir.parent / "data" / "cache"
        return cls(nli, agg, docs, config, cache_dir=cache)

    @property
    def encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            from .retrieval.dense import DEFAULT_MODEL

            self._encoder = SentenceTransformer(DEFAULT_MODEL)
        return self._encoder

    def _agent(self, docs: list[Document], cache: bool = True) -> VerificationAgent:
        mode = self.config["retrieval"]
        kwargs = {"model": self.encoder} if mode != "bm25" else {}
        if cache and self.cache_dir is not None and mode != "bm25":
            kwargs["cache_dir"] = self.cache_dir
        retriever = Retriever(docs, mode, **kwargs)
        return VerificationAgent(
            retriever,
            self.nli,
            self.aggregator,
            k=self.config["k"],
            max_iters=self.config["max_iters"],
            stop_confidence=self.config["stop_confidence"],
            search_again=self.config["search_again"],
        )

    def verify(self, claim: str, abstain_below: float | None = None) -> Verdict:
        if self.corpus_agent is None:
            raise ValueError("no corpus loaded; use verify_against(claim, documents)")
        return self.corpus_agent.verify(claim, abstain_below)

    def verify_against(
        self, claim: str, documents: dict[str, str], abstain_below: float | None = None
    ) -> Verdict:
        """Verify a claim against documents supplied by the caller."""
        agent = self._agent(documents_from_texts(documents), cache=False)
        return agent.verify(claim, abstain_below)
