import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.agent import parse_json_action
from app.services.container import build_services
from app.services.llm import AgentReply, OllamaProvider, ToolCall, ToolSpec, ToolsUnsupported
from tests.conftest import FakeEmbedder, wait_for_status
from tests.fake_ollama import FakeOllama


class ScriptedModel:
    """Plays back tool calls, records what the agent sends, and streams like a normal model."""

    def __init__(self, script=None, native=True):
        self.script = list(script or [])
        self.native = native
        self.tool_turns = []
        self.streams = []

    def chat_tools(self, system, messages, tools):
        self.tool_turns.append({"system": system, "messages": list(messages), "tools": tools})
        if not self.native:
            raise ToolsUnsupported("scripted")
        if not self.script:
            return AgentReply("Final answer.", [])
        step = self.script.pop(0)
        if isinstance(step, str):
            return AgentReply(step, [])
        return AgentReply("", [ToolCall(f"c{len(self.tool_turns)}", name, args) for name, args in step])

    def stream(self, system, history, prompt):
        self.streams.append({"system": system, "prompt": prompt})
        if system.startswith("You rewrite follow-up questions"):
            yield getattr(self, "rewrite_reply", None) or prompt.split("Follow-up question: ")[1].split("\n")[0]
            return
        if system.startswith("You describe one part of a codebase"):
            yield "Title: Sample module\nSummary: Sample summary."
            return
        if "reply with only a JSON object" in system:
            yield self.script.pop(0) if self.script else '{"answer": "JSON answer"}'
            return
        yield "Synthesised "
        yield "answer."


def _client(settings, fake_clone, model):
    services = build_services(settings, embedder=FakeEmbedder(), generator=model, clone=fake_clone)
    return TestClient(create_app(settings, services)), services


def _ask(client, question, repo_id):
    response = client.post(f"/api/repos/{repo_id}/chat", json={"question": question, "mode": "deep"})
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def _index(client):
    repo_id = client.post("/api/repos", json={"url": "acme/sample"}).json()["id"]
    assert wait_for_status(client, repo_id)["status"] == "ready"
    return repo_id


def test_agent_researches_with_tools_then_answers(settings, fake_clone):
    model = ScriptedModel(
        [
            [("find_symbol", {"name": "slugify"})],
            [("read_symbol", {"name": "slugify"}), ("get_callers", {"name": "slugify"})],
            "slugify lowercases text, see `pkg/utils.py:1-2`. It is called by authenticate_user.",
        ]
    )
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "Who uses slugify?", _index(client))

    types = [e["type"] for e in events]
    assert types[:4] == ["step"] * 4 and "sources" in types and types[-1] == "done"
    seed_step, *steps = [e["step"] for e in events if e["type"] == "step"]
    assert seed_step["tool"] == "retrieve" and seed_step["title"] == "Searched the index"
    assert [s["tool"] for s in steps] == ["find_symbol", "read_symbol", "get_callers"]
    assert steps[0]["title"] == "Looked up slugify" and steps[0]["detail"] == "1 match"
    assert steps[1]["location"] == {"path": "pkg/utils.py", "start": 1, "end": 2}
    assert steps[2]["detail"] == "1 call"

    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert sources[0]["path"] == "pkg/utils.py" and sources[0]["match"] == "agent"
    answer = "".join(e["text"] for e in events if e["type"] == "token")
    assert answer.startswith("slugify lowercases text")

    # Tool results were fed back to the model, and it was given the tool definitions.
    last = model.tool_turns[-1]
    tool_results = [m for m in last["messages"] if m.role == "tool"]
    assert any("authenticate_user" in m.content for m in tool_results)
    assert {t.name for t in last["tools"]} >= {"search_code", "read_code", "get_callees", "list_modules"}
    assert "acme/sample" in last["system"]


def test_step_limit_then_synthesis_from_evidence(settings, fake_clone):
    model = ScriptedModel([[("search_code", {"query": "password"})]] * 10)
    client, _ = _client(replace(settings, agent_max_steps=2), fake_clone, model)
    with client:
        events = _ask(client, "How are passwords checked?", _index(client))
    assert len([e for e in events if e["type"] == "step" and e["step"]["tool"] != "retrieve"]) == 2
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Synthesised answer."
    synthesis = model.streams[-1]["prompt"]
    assert "## Code context" in synthesis and "pkg/core.py" in synthesis


def test_json_protocol_when_model_has_no_tool_calling(settings, fake_clone):
    model = ScriptedModel(
        [
            '{"tool": "read_code", "args": {"path": "core.py", "start_line": 6, "end_line": 8}}',
            '{"answer": "Checked in `pkg/core.py:6-8`."}',
        ],
        native=False,
    )
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "Where is the password checked?", _index(client))
    steps = [e["step"] for e in events if e["type"] == "step" and e["step"]["tool"] != "retrieve"]
    assert steps[0]["title"] == "Read pkg/core.py:6–8"  # short path resolved to the indexed file
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Checked in `pkg/core.py:6-8`."


def test_bad_tool_calls_are_reported_and_research_continues(settings, fake_clone):
    model = ScriptedModel(
        [
            [("delete_everything", {})],
            [("read_code", {"path": "nope.py"})],
            [("find_symbol", {"name": "zzz_missing"})],
            "Could not find it.",
        ]
    )
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "Where is zzz_missing?", _index(client))
    steps = [e["step"] for e in events if e["type"] == "step" and e["step"]["tool"] != "retrieve"]
    assert steps[0]["error"] and steps[1]["error"] and steps[2]["detail"] == "no match"
    assert events[-1]["type"] == "done"


def test_agent_starts_from_the_index_search(settings, fake_clone):
    """Deep mode is seeded with Fast mode's search, so an immediate answer is still grounded."""
    model = ScriptedModel(["I already know the answer."])  # no tool calls, no citations
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "What does authenticate_user do?", _index(client))
    steps = [e["step"] for e in events if e["type"] == "step"]
    assert [s["tool"] for s in steps] == ["retrieve"]
    first_message = model.tool_turns[0]["messages"][0].content
    assert "A search of the index already found these excerpts" in first_message and "pkg/core.py" in first_message
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert any(s["path"] == "pkg/core.py" for s in sources)
    # The uncited answer is rewritten from the evidence.
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Synthesised answer."


def test_fast_mode_is_unchanged(client):
    repo_id = _index(client)
    response = client.post(f"/api/repos/{repo_id}/chat", json={"question": "What does slugify do?"})
    assert json.loads(response.text.splitlines()[0])["type"] == "sources"


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"tool": "find_symbol", "args": {"name": "x"}}', ("", "find_symbol", {"name": "x"})),
        ('Sure! {"tool": "list_modules"} ', ("", "list_modules", {})),
        ('{"answer": "It works."}', ("It works.", None, None)),
        ("Plain text answer.", ("Plain text answer.", None, None)),
    ],
)
def test_parse_json_action(text, expected):
    reply = parse_json_action(text)
    answer, tool, args = expected
    assert reply.text == answer
    if tool:
        assert reply.tool_calls[0].name == tool and reply.tool_calls[0].arguments == args
    else:
        assert reply.tool_calls == []


def test_ollama_tool_calling_payload_and_fallback(settings):
    fake = FakeOllama()
    provider = OllamaProvider(replace(settings, llm_provider="ollama"), transport=fake.transport())
    fake.tool_replies = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "find_symbol", "arguments": {"name": "x"}}}],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "read_code", "arguments": '{"path": "a.py"}'}}],
        },
    ]
    from app.services.llm import AgentMessage

    tools = [ToolSpec("find_symbol", "Look up", {"type": "object", "properties": {"name": {"type": "string"}}})]
    first = provider.chat_tools("SYS", [AgentMessage("user", "Q")], tools)
    assert first.tool_calls[0].name == "find_symbol" and first.tool_calls[0].arguments == {"name": "x"}
    body = fake.requests[-1]["body"]
    assert body["stream"] is False and body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["name"] == "find_symbol"

    history = [
        AgentMessage("user", "Q"),
        AgentMessage("assistant", "", first.tool_calls),
        AgentMessage("tool", "result text", tool_name="find_symbol", tool_call_id=first.tool_calls[0].id),
    ]
    second = provider.chat_tools("SYS", history, tools)
    assert second.tool_calls[0].arguments == {"path": "a.py"}  # JSON-string arguments are decoded
    sent = fake.requests[-1]["body"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "tool"]
    assert sent[2]["tool_calls"][0]["function"]["name"] == "find_symbol"
    assert sent[3] == {"role": "tool", "content": "result text", "tool_name": "find_symbol"}

    fake.no_tools = True
    with pytest.raises(ToolsUnsupported):
        provider.chat_tools("SYS", [AgentMessage("user", "Q")], tools)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            '{"name": "find_symbol", "arguments": {"name": {"type": "string", "value": "sign_bytes"}}}',
            [("find_symbol", {"name": "sign_bytes"})],
        ),
        (
            'Calling a tool:\n{"name": "read_code", "arguments": "{\\"path\\": \\"a.py\\"}"}',
            [("read_code", {"path": "a.py"})],
        ),
        ('{"function": {"name": "list_modules", "parameters": {}}}', [("list_modules", {})]),
        (
            '{"name": "find_symbol", "arguments": {"name": "a"}}\n{"name": "get_callers", "arguments": {"name": "a"}}',
            [("find_symbol", {"name": "a"}), ("get_callers", {"name": "a"})],
        ),
        ('The config is {"name": "app", "debug": true}.', []),
        ("No JSON here.", []),
    ],
)
def test_tool_calls_written_as_text_are_recovered(text, expected):
    from app.services.agent import tool_calls_in_text

    assert [(c.name, c.arguments) for c in tool_calls_in_text(text)] == expected


def test_agent_follows_tool_calls_written_in_text(settings, fake_clone):
    """Small local models put the tool call JSON in the message text instead of tool_calls."""
    model = ScriptedModel(
        [
            '{"name": "find_symbol", "arguments": {"name": {"type": "string", "value": "slugify"}}}',
            "slugify is in `pkg/utils.py:1-2`.",
        ]
    )
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "Where is slugify?", _index(client))
    steps = [e["step"] for e in events if e["type"] == "step" and e["step"]["tool"] != "retrieve"]
    assert [(s["tool"], s["title"]) for s in steps] == [("find_symbol", "Looked up slugify")]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "slugify is in `pkg/utils.py:1-2`."


def test_unusable_final_answers_are_rewritten_from_evidence(settings, fake_clone):
    model = ScriptedModel(
        [
            [("read_symbol", {"name": "slugify"})],
            "It seems there was an error.\n<tool_response>\npkg/utils.py lines 1-2:\n    1  def slugify(text):\n</tool_response>",
        ]
    )
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "What does slugify do?", _index(client))
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Synthesised answer."
    assert "pkg/utils.py" in model.streams[-1]["prompt"]


@pytest.mark.parametrize(
    "text,has_evidence,ok",
    [
        ("slugify lowercases text, see `pkg/utils.py:1-2`.", True, True),
        ("slugify lowercases text.", True, False),  # read code but cited none of it
        ("Nothing relevant was found.", False, True),
        ("<tool_response>code</tool_response>", True, False),
        ('{"name": "read_code", "arguments": {"path": "a.py"}}', True, False),
        ("   ", False, False),
    ],
)
def test_usable_answer(text, has_evidence, ok):
    from app.services.agent import usable_answer

    assert usable_answer(text, has_evidence) is ok


def test_list_files_matches_nested_folders_and_bad_paths_get_suggestions(settings, fake_clone):
    model = ScriptedModel(
        [[("list_files", {"folder": "pkg"}), ("read_code", {"path": "pkg/util.py"})], "Done, see `pkg/utils.py:1-2`."]
    )
    client, _ = _client(settings, fake_clone, model)
    with client:
        events = _ask(client, "List pkg", _index(client))
    steps = [e["step"] for e in events if e["type"] == "step" and e["step"]["tool"] != "retrieve"]
    assert steps[0]["detail"] == "3 files"
    tool_results = [m.content for m in model.tool_turns[-1]["messages"] if m.role == "tool"]
    assert "Did you mean: pkg/utils.py" in tool_results[1]
