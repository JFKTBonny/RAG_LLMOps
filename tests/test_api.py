import pytest
from fastapi.testclient import TestClient

from rag_project.api import app
from rag_project.llm import LLMUnavailableError


@pytest.fixture
def client(pipeline):
    app.state.pipeline = pipeline
    with TestClient(app) as c:
        yield c
    app.state.pipeline = None


def test_ask(client):
    resp = client.post("/ask", json={"question": "How many vacation days?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answered"] and body["sources"]
    assert resp.headers["x-request-id"]


def test_ask_rejects_empty_question(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422


def test_ask_returns_503_when_llm_down(client, fake_llm, monkeypatch):
    def down(*a, **kw):
        raise LLMUnavailableError("Ollama not reachable")

    monkeypatch.setattr(fake_llm, "generate", down)
    assert client.post("/ask", json={"question": "How many vacation days?"}).status_code == 503


def test_health_and_ingest(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/ingest", json={}).json()["unchanged"] == ["handbook.txt"]
