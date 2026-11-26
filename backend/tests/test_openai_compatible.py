"""The OpenAI-compatible provider (OpenRouter, Groq, ...), against a fake HTTP API."""

import json
from dataclasses import replace

import httpx
import pytest

from app.core.errors import ConfigurationError
from app.services.llm import (
    AgentMessage,
    ChatTurn,
    OllamaProvider,
    OpenAICompatibleProvider,
    ToolCall,
    ToolSpec,
    ToolsUnsupported,
    build_provider,
)
from tests.fake_ollama import FakeOllama


class FakeChatAPI:
    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[httpx.Response] = []

    def transport(self) -> httpx.MockTransport:
        def handle(request: httpx.Request) -> httpx.Response:
            self.requests.append(
                {
                    "path": request.url.path,
                    "auth": request.headers.get("authorization"),
                    "body": json.loads(request.content),
                }
            )
            return self.replies.pop(0)

        return httpx.MockTransport(handle)


def sse(*events: dict) -> httpx.Response:
    lines = [": keep-alive", ""] + [f"data: {json.dumps(e)}\n" for e in events] + ["data: [DONE]", ""]
    return httpx.Response(200, text="\n".join(lines), headers={"content-type": "text/event-stream"})


@pytest.fixture
def api_settings(settings):
    return replace(
        settings, llm_provider="openai", openai_api_key="sk-test", generation_model_override="vendor/model:free"
    )


@pytest.fixture
def api():
    return FakeChatAPI()


@pytest.fixture
def provider(api_settings, api):
    ollama = OllamaProvider(api_settings, transport=FakeOllama().transport())
    return OpenAICompatibleProvider(api_settings, transport=api.transport(), embedder=ollama)


def test_auto_selection_and_shared_vector_space(settings):
    auto = replace(settings, llm_provider="auto", gemini_api_key=None, openai_api_key="sk")
    assert auto.provider == "openai" and isinstance(build_provider(auto), OpenAICompatibleProvider)
    ollama = replace(settings, llm_provider="ollama")
    # Embeddings come from Ollama either way, so switching provider doesn't need a re-index.
    assert auto.embedding_id == ollama.embedding_id == "ollama:nomic-embed-text"


def test_streams_tokens_with_bearer_key(provider, api):
    api.replies.append(
        sse(
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
        )
    )
    assert "".join(provider.stream("SYS", [ChatTurn("user", "hi")], "Q")) == "Hello"
    sent = api.requests[-1]
    assert sent["path"].endswith("/chat/completions") and sent["auth"] == "Bearer sk-test"
    assert sent["body"]["model"] == "vendor/model:free" and sent["body"]["stream"] is True
    assert [m["role"] for m in sent["body"]["messages"]] == ["system", "user", "user"]


def test_rate_limits_are_retried(provider, api, monkeypatch):
    monkeypatch.setattr("app.services.llm.time.sleep", lambda s: None)
    api.replies += [
        httpx.Response(429, json={"error": {"message": "slow down"}}),
        sse({"choices": [{"delta": {"content": "ok"}}]}),
    ]
    assert "".join(provider.stream("S", [], "Q")) == "ok"


def test_bad_key_and_unknown_model_are_clear(provider, api):
    api.replies.append(httpx.Response(401, json={"error": {"message": "User not found."}}))
    with pytest.raises(ConfigurationError, match="rejected the API key"):
        list(provider.stream("S", [], "Q"))
    api.replies.append(httpx.Response(404, json={"error": {"message": "No endpoints found"}}))
    with pytest.raises(ConfigurationError, match="no model 'vendor/model:free'"):
        list(provider.stream("S", [], "Q"))


def test_tool_calls_round_trip(provider, api):
    reply = {
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search_code", "arguments": '{"query": "sign"}'},
                        }
                    ],
                }
            }
        ]
    }
    api.replies.append(httpx.Response(200, json=reply))
    history = [
        AgentMessage("user", "Q"),
        AgentMessage("assistant", "", [ToolCall("c0", "list_modules", {})]),
        AgentMessage("tool", "modules...", tool_name="list_modules", tool_call_id="c0"),
    ]
    out = provider.chat_tools("SYS", history, [ToolSpec("search_code", "Search", {"type": "object"})])
    assert out.tool_calls == [ToolCall("c1", "search_code", {"query": "sign"})]
    sent = api.requests[-1]["body"]
    assert sent["tools"][0]["function"]["name"] == "search_code"
    assert sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert sent["messages"][3] == {"role": "tool", "content": "modules...", "tool_call_id": "c0"}


def test_models_without_tool_support_fall_back(provider, api):
    api.replies.append(httpx.Response(404, json={"error": {"message": "No endpoints found that support tool use"}}))
    with pytest.raises(ToolsUnsupported):
        provider.chat_tools("S", [AgentMessage("user", "Q")], [ToolSpec("t", "d", {"type": "object"})])
    assert len(api.requests) == 1  # not retried


def test_status_needs_key_and_local_embeddings(api_settings, provider):
    assert provider.status().ready
    missing_key = OpenAICompatibleProvider(replace(api_settings, openai_api_key=None))
    assert "OPENAI_API_KEY" in missing_key.status().message
