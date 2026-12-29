from fastapi.testclient import TestClient

from veritas.agents.verifier import VerificationAgent
from veritas.api import main as api
from veritas.data import documents_from_texts
from veritas.pipeline import Veritas
from veritas.retrieval.hybrid import Retriever

CORPUS = {
    "d1": "The bridge was opened in 1932. It is made of steel.",
    "d2": "The museum is not open on mondays. Tickets cost ten dollars.",
    "d3": "Rainfall in the valley is low during summer.",
    "d4": "The old castle attracts many visitors.",
}


def agent(nli, agg, **kw):
    return VerificationAgent(Retriever(documents_from_texts(CORPUS), "bm25"), nli, agg, **kw)


def test_agent_supports_with_evidence_and_trace(nli, aggregator):
    v = agent(nli, aggregator).verify("The bridge was opened in 1932.")
    assert v.label == "SUPPORTED"
    assert v.evidence[0].doc_id == "d1" and v.evidence[0].relation == "supports"
    assert v.trace[0].action == "search+read" and "d1" in v.trace[0].new_docs


def test_agent_contradicts(nli, aggregator):
    v = agent(nli, aggregator).verify("The museum is open on mondays.")
    assert v.label == "CONTRADICTED"
    assert v.evidence[0].doc_id == "d2"


def test_agent_searches_again_then_says_not_enough_info(nli, aggregator):
    v = agent(nli, aggregator, k=1, stop_confidence=1.01).verify("The valley has a castle.")
    assert v.label == "NOT_ENOUGH_INFO"
    assert v.evidence == []
    searches = [s for s in v.trace if s.action == "search+read"]
    assert len(searches) >= 2 and searches[1].new_docs  # it searched again and read more
    assert "no sentence supports" in searches[1].detail


def test_agent_abstains_when_unsure(nli, aggregator):
    v = agent(nli, aggregator, abstain_below=0.999).verify("The bridge was opened in 1932.")
    assert v.abstained and v.label == "NOT_ENOUGH_INFO"
    assert v.trace[-1].action == "abstain"


def test_agent_uses_calculator_for_numeric_claims(nli, aggregator):
    docs = {"A": "2024 revenue was $100 million.", "B": "2025 revenue was $110 million."}
    r = Retriever(documents_from_texts(docs), "bm25")
    v = VerificationAgent(r, nli, aggregator).verify(
        "The company increased its revenue by 25% in 2025."
    )
    assert v.label == "CONTRADICTED" and v.decided_by == "calculator"
    assert "+10.0%" in v.calculation
    assert {e.doc_id for e in v.evidence} == {"A", "B"}


def test_api_verify(nli, aggregator, monkeypatch):
    engine = Veritas(nli, aggregator, config={"retrieval": "bm25"})
    monkeypatch.setattr(api, "get_engine", lambda: engine)
    client = TestClient(api.app)
    assert client.get("/health").json() == {"status": "ok"}

    r = client.post(
        "/verify",
        json={
            "claim": "The company increased its revenue by 25% in 2025.",
            "documents": {
                "A": "2024 revenue was $100 million.",
                "B": "2025 revenue was $110 million.",
            },
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "CONTRADICTED"
    assert sorted(body["sources"]) == ["A", "B"]
    assert body["trace"][-1]["action"] == "calculator"

    docs = {"d1": CORPUS["d1"]}
    r = client.post(
        "/verify",
        json={
            "claim": "The bridge was opened in 1932.",
            "documents": docs,
            "min_confidence": 0.9999,
        },
    )
    assert r.json()["abstained"] and r.json()["label"] == "NOT_ENOUGH_INFO"
    r = client.post(
        "/verify",
        json={"claim": "The bridge was opened in 1932.", "documents": docs, "min_confidence": 0},
    )
    assert r.json()["label"] == "SUPPORTED" and r.json()["sources"] == ["d1"]

    r = client.post("/verify", json={"claim": "The bridge was opened in 1932."})
    assert r.status_code == 400  # no corpus loaded and no documents sent
    assert client.post("/verify", json={"claim": ""}).status_code == 422
