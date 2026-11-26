import json
from dataclasses import replace

import httpx
import pytest

from app.core.errors import ConfigurationError
from app.services.llm import (
    AgentMessage,
    ChatTurn,
    OllamaProvider,
    OpenRouterProvider,
    ToolCall,
    ToolSpec,
    ToolsUnsupported,
    build_provider,
)
from tests.fake_ollama import FakeOllama


@pytest.fixture
def or_settings(settings):
    return replace(
        settings,
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        generation_model_override=None,
        embedding_model_override=None,
    )


class FakeOpenRouter:
    def __init__(self):
        self.requests: list[dict] = []
        self.responses: list[httpx.Response] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append({"headers": dict(request.headers), "body": json.loads(request.content)})
        return self.responses.pop(0)

    def transport(self):
        return httpx.MockTransport(self.handler)


def make_provider(settings, fake, ollama=None):
    ollama = ollama or FakeOllama(models=("nomic-embed-text:latest",))
    embedder = OllamaProvider(settings, transport=ollama.transport())
    return OpenRouterProvider(settings, transport=fake.transport(), embedder=embedder)


def test_selection_and_defaults(or_settings):
    assert or_settings.provider == "openrouter"
    assert or_settings.generation_model == "openrouter/free"
    assert or_settings.embedding_model == "nomic-embed-text"
    # Same vector space as plain Ollama, so switching doesn't force a re-index.
    assert or_settings.embedding_id == "ollama:nomic-embed-text"
    assert isinstance(build_provider(or_settings), OpenRouterProvider)
    auto = replace(or_settings, llm_provider="auto", gemini_api_key=None)
    assert auto.provider == "openrouter"
    assert replace(auto, openrouter_api_key=None).provider == "ollama"


def test_status(or_settings):
    fake = FakeOpenRouter()
    assert make_provider(or_settings, fake).status().ready
    assert "OPENROUTER_API_KEY" in make_provider(replace(or_settings, openrouter_api_key=None), fake).status().message
    missing = make_provider(or_settings, fake, FakeOllama(models=("qwen2.5-coder:7b",))).status()
    assert not missing.ready and "ollama pull nomic-embed-text" in missing.message


def test_stream_parses_sse(or_settings):
    fake = FakeOpenRouter()
    sse = (
        ": OPENROUTER PROCESSING\n\n"
        'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"world"}}]}\n\n'
        "data: [DONE]\n\n"
    )
    fake.responses.append(httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"}))
    provider = make_provider(or_settings, fake)
    out = "".join(provider.stream("sys", [ChatTurn("user", "hi"), ChatTurn("assistant", "yo")], "question"))
    assert out == "Hello world"
    req = fake.requests[0]
    assert req["headers"]["authorization"] == "Bearer sk-or-test"
    assert req["body"]["model"] == "openrouter/free" and req["body"]["stream"] is True
    assert [m["role"] for m in req["body"]["messages"]] == ["system", "user", "assistant", "user"]


def test_stream_retries_rate_limit(or_settings, monkeypatch):
    monkeypatch.setattr("app.services.llm.time.sleep", lambda _s: None)
    fake = FakeOpenRouter()
    fake.responses.append(httpx.Response(429, json={"error": {"message": "rate limited", "code": 429}}))
    fake.responses.append(httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'))
    assert "".join(make_provider(or_settings, fake).stream("s", [], "q")) == "ok"


def test_bad_key_is_a_configuration_error(or_settings):
    fake = FakeOpenRouter()
    fake.responses.append(httpx.Response(401, json={"error": {"message": "No auth credentials found"}}))
    with pytest.raises(ConfigurationError):
        list(make_provider(or_settings, fake).stream("s", [], "q"))


def test_chat_tools_round_trip(or_settings):
    fake = FakeOpenRouter()
    fake.responses.append(
        httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {"name": "search_code", "arguments": '{"query": "login"}'},
                                }
                            ],
                        }
                    }
                ]
            },
        )
    )
    provider = make_provider(replace(or_settings, openrouter_fallback_models=["qwen/qwen3-coder:free"]), fake)
    tools = [ToolSpec("search_code", "Search", {"type": "object", "properties": {"query": {"type": "string"}}})]
    history = [
        AgentMessage("user", "Q"),
        AgentMessage("assistant", "", [ToolCall("call_1", "list_files", {})]),
        AgentMessage("tool", "a.py", tool_name="list_files", tool_call_id="call_1"),
    ]
    reply = provider.chat_tools("sys", history, tools)
    assert reply.tool_calls == [ToolCall("call_abc", "search_code", {"query": "login"})]
    assert reply.text == ""
    body = fake.requests[0]["body"]
    assert body["tools"][0]["function"]["name"] == "search_code"
    assert body["models"] == ["openrouter/free", "qwen/qwen3-coder:free"]
    assistant, tool = body["messages"][2], body["messages"][3]
    assert assistant["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "list_files", "arguments": "{}"},
    }
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}


def test_chat_tools_unsupported(or_settings):
    fake = FakeOpenRouter()
    fake.responses.append(httpx.Response(404, json={"error": {"message": "No endpoints found that support tool use"}}))
    with pytest.raises(ToolsUnsupported):
        make_provider(or_settings, fake).chat_tools("s", [AgentMessage("user", "q")], [])
