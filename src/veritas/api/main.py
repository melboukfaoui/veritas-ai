"""HTTP API.

    uvicorn veritas.api.main:app --port 8000

POST /verify  {"claim": "...", "documents": {"A": "...", "B": "..."}}   -> verdict
POST /verify  {"claim": "..."}            -> verdict against the SciFact corpus (if loaded)
GET  /health
"""

from __future__ import annotations

import os
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..pipeline import Veritas


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=1000)
    documents: dict[str, str] | None = Field(
        default=None, description="doc_id -> text. Omit to search the built-in corpus."
    )
    min_confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Abstain below this confidence. Default: the threshold fitted on "
        "validation data. 0 = never abstain.",
    )


class EvidenceOut(BaseModel):
    doc_id: str
    sentence_index: int
    text: str
    relation: str
    score: float


class StepOut(BaseModel):
    action: str
    detail: str
    new_docs: list[str] = []
    confidence: float | None = None


class VerifyResponse(BaseModel):
    claim: str
    label: str
    confidence: float
    probabilities: dict[str, float]
    evidence: list[EvidenceOut]
    sources: list[str]
    abstained: bool
    decided_by: str
    calculation: str | None
    trace: list[StepOut]
    latency_ms: float


@lru_cache(maxsize=1)
def get_engine() -> Veritas:
    return Veritas.load(
        os.environ.get("VERITAS_MODEL_DIR", "models"),
        with_corpus=os.environ.get("VERITAS_LOAD_CORPUS", "1") == "1",
    )


app = FastAPI(title="Veritas", version="0.1.0", description="Evidence-grounded claim verification")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/verify", response_model=VerifyResponse)
def verify(req: VerifyRequest) -> VerifyResponse:
    engine = get_engine()
    t = time.perf_counter()
    if req.documents:
        if len(req.documents) > 200:
            raise HTTPException(413, "at most 200 documents per request")
        verdict = engine.verify_against(req.claim, req.documents, req.min_confidence)
    elif engine.corpus_agent is not None:
        verdict = engine.verify(req.claim, req.min_confidence)
    else:
        raise HTTPException(400, "no corpus loaded on the server: send `documents`")
    d = verdict.to_dict()
    d["sources"] = list(dict.fromkeys(e["doc_id"] for e in d["evidence"]))
    d["latency_ms"] = 1000 * (time.perf_counter() - t)
    return VerifyResponse(**d)
