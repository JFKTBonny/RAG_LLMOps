from rag_project.config import Settings


def test_environment_overrides(monkeypatch):
    monkeypatch.setenv("RAG_LLM_MODEL", "llama3.1")
    monkeypatch.setenv("RAG_TOP_N", "5")
    s = Settings(_env_file=None)
    assert s.llm_model == "llama3.1" and s.top_n == 5
