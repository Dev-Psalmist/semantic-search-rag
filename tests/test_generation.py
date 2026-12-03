import sys
from types import SimpleNamespace

from rag_search.generation import generate_answer


def test_generate_answer_returns_context_without_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    answer = generate_answer("What is RAG?", ["[ai_basics.md] RAG retrieves context."])

    assert "No generation API key is configured" in answer
    assert "[ai_basics.md] RAG retrieves context." in answer


def test_generate_answer_uses_configured_openai_compatible_client(monkeypatch):
    calls = {}

    class FakeCompletions:
        def create(self, **kwargs):
            calls.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="RAG retrieves relevant context."))]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            calls["client"] = kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))

    answer = generate_answer("What is RAG?", ["[ai_basics.md] RAG retrieves context."])

    assert answer == "RAG retrieves relevant context."
    assert calls["client"]["api_key"] == "test-key"
    assert calls["client"]["base_url"] == "https://example.test/v1"
    assert calls["model"] == "test-model"
    assert "[ai_basics.md] RAG retrieves context." in calls["messages"][0]["content"]
    assert calls["temperature"] == 0.1
