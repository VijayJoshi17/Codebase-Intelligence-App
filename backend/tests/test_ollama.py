import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.errors import ConfigurationError
from app.main import create_app
from app.services.container import build_services
from app.services.llm import ChatTurn, GeminiProvider, OllamaProvider, build_provider
from tests.conftest import wait_for_status
from tests.fake_ollama import FakeOllama


@pytest.fixture
def ollama_settings(settings):
    return replace(settings, llm_provider="ollama")


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def provider(ollama_settings, fake):
    return OllamaProvider(ollama_settings, transport=fake.transport())


def test_provider_selection():
    base = replace(Settings(), openai_api_key=None)  # ignore a key in the developer's .env
    assert replace(base, llm_provider="auto", gemini_api_key=None).provider == "ollama"
    assert replace(base, llm_provider="auto", gemini_api_key="k").provider == "gemini"
    assert replace(base, llm_provider="ollama", gemini_api_key="k").provider == "ollama"
    ollama = replace(base, llm_provider="ollama", generation_model_override=None, embedding_model_override=None)
    assert (ollama.generation_model, ollama.embedding_model) == ("qwen2.5-coder:7b", "nomic-embed-text")
    assert ollama.embedding_id == "ollama:nomic-embed-text"
    assert isinstance(build_provider(ollama), OllamaProvider)
    assert isinstance(build_provider(replace(base, llm_provider="gemini")), GeminiProvider)


def test_embeddings_use_task_prefixes(provider, fake):
    vectors = provider.embed_documents(["def a(): pass", "def b(): pass"])
    assert len(vectors) == 2
    assert fake.requests[-1]["body"]["input"] == ["search_document: def a(): pass", "search_document: def b(): pass"]
    provider.embed_query("where is a?")
    assert fake.requests[-1]["body"]["input"] == ["search_query: where is a?"]


def test_chat_streams_tokens_with_system_history_and_context_size(provider, fake):
    tokens = list(provider.stream("SYSTEM", [ChatTurn("user", "hi"), ChatTurn("assistant", "hello")], "PROMPT"))
    assert "".join(tokens).strip() == "Hello from Ollama."
    body = fake.requests[-1]["body"]
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "user"]
    assert body["messages"][0]["content"] == "SYSTEM" and body["messages"][-1]["content"] == "PROMPT"
    assert body["stream"] is True and body["options"]["num_ctx"] == 8192


def test_think_is_only_sent_when_configured(ollama_settings, fake):
    list(OllamaProvider(ollama_settings, transport=fake.transport()).stream("S", [], "P"))
    assert "think" not in fake.requests[-1]["body"]
    off = replace(ollama_settings, ollama_think="false")
    list(OllamaProvider(off, transport=fake.transport()).stream("S", [], "P"))
    assert fake.requests[-1]["body"]["think"] is False


def test_status_reports_missing_models_and_unreachable_server(provider, fake):
    assert provider.status().ready
    fake.models = ["nomic-embed-text:latest"]
    status = provider.status()
    assert not status.ready and "ollama pull qwen2.5-coder:7b" in status.message
    fake.down = True
    status = provider.status()
    assert not status.ready and "Cannot reach Ollama" in status.message


def test_missing_model_and_connection_errors_are_clear(provider, fake):
    fake.models = []
    with pytest.raises(ConfigurationError, match="ollama pull nomic-embed-text"):
        provider.embed_query("x")
    with pytest.raises(ConfigurationError, match="ollama pull qwen2.5-coder:7b"):
        list(provider.stream("s", [], "p"))
    fake.down = True
    with pytest.raises(ConfigurationError, match="Cannot reach Ollama"):
        provider.embed_query("x")


def test_full_flow_with_ollama_provider(ollama_settings, fake, fake_clone):
    provider = OllamaProvider(ollama_settings, transport=fake.transport())
    services = build_services(ollama_settings, embedder=provider, generator=provider, clone=fake_clone)
    with TestClient(create_app(ollama_settings, services)) as client:
        health = client.get("/api/health").json()
        assert health["provider"] == "ollama" and health["llm_configured"] is True
        assert health["generation_model"] == "qwen2.5-coder:7b"

        repo_id = client.post("/api/repos", json={"url": "https://github.com/acme/sample"}).json()["id"]
        repo = wait_for_status(client, repo_id)
        assert repo["status"] == "ready" and repo["embedding_model"] == "ollama:nomic-embed-text"

        response = client.post(f"/api/repos/{repo_id}/chat", json={"question": "How does authenticate_user work?"})
        events = [json.loads(line) for line in response.text.splitlines()]
        assert events[0]["type"] == "sources"
        assert "pkg/core.py" in {source["path"] for source in events[0]["sources"]}
        assert "".join(e["text"] for e in events if e["type"] == "token").strip() == "Hello from Ollama."
        assert events[-1] == {"type": "done"}

        # Ollama stopped: health explains, and indexing is refused with the same message.
        fake.down = True
        health = client.get("/api/health").json()
        assert health["llm_configured"] is False and "Cannot reach Ollama" in health["llm_message"]
        refused = client.post("/api/repos", json={"url": "https://github.com/acme/other"})
        assert refused.status_code == 503 and "Cannot reach Ollama" in refused.json()["detail"]


def test_switching_embedding_model_requires_reindex(ollama_settings, fake, fake_clone):
    provider = OllamaProvider(ollama_settings, transport=fake.transport())
    services = build_services(ollama_settings, embedder=provider, generator=provider, clone=fake_clone)
    with TestClient(create_app(ollama_settings, services)) as client:
        repo_id = client.post("/api/repos", json={"url": "https://github.com/acme/sample"}).json()["id"]
        wait_for_status(client, repo_id)

    # Restart the server configured with a different embedding model.
    fake.models.append("mxbai-embed-large")
    switched = replace(ollama_settings, embedding_model_override="mxbai-embed-large")
    provider = OllamaProvider(switched, transport=fake.transport())
    services = build_services(switched, embedder=provider, generator=provider, clone=fake_clone)
    with TestClient(create_app(switched, services)) as client:
        repo = client.get(f"/api/repos/{repo_id}").json()
        assert repo["needs_reindex"] is True
        blocked = client.post(f"/api/repos/{repo_id}/chat", json={"question": "hi"})
        assert blocked.status_code == 409 and "Re-index" in blocked.json()["detail"]

        # Submitting again (even without force) re-indexes with the new model.
        client.post("/api/repos", json={"url": "https://github.com/acme/sample"})
        repo = wait_for_status(client, repo_id)
        assert repo["embedding_model"] == "ollama:mxbai-embed-large" and repo["needs_reindex"] is False
        assert len(fake_clone.calls) == 2
