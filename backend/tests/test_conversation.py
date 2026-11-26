import json
from dataclasses import replace

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.container import build_services
from app.services.conversation import standalone_question
from app.services.llm import ChatTurn
from tests.conftest import FakeEmbedder, FakeGenerator
from tests.test_api import _index

HISTORY = [
    ChatTurn("user", "Which function checks passwords?"),
    ChatTurn("assistant", "`authenticate_user` in `pkg/core.py:6-8` does."),
]


class Scripted:
    def __init__(self, *pieces, error=None):
        self.pieces, self.error, self.calls = pieces, error, []

    def stream(self, system, history, prompt):
        self.calls.append({"system": system, "prompt": prompt})
        if self.error:
            raise self.error
        yield from self.pieces


def test_no_history_means_no_rewrite_call():
    model = Scripted("unused")
    assert standalone_question(model, "What is this?", [], 6) == "What is this?"
    assert model.calls == []


def test_rewrite_uses_the_conversation_and_cleans_the_reply():
    model = Scripted(
        "<think>they mean authenticate_user</think>\n",
        'Standalone question: "How does ',
        'authenticate_user hash it?"\nextra',
    )
    out = standalone_question(model, "How does it hash it?", HISTORY, 6)
    assert out == "How does authenticate_user hash it?"
    prompt = model.calls[0]["prompt"]
    assert "pkg/core.py:6-8" in prompt and "Follow-up question: How does it hash it?" in prompt


def test_rewrite_failures_fall_back_to_the_question():
    assert standalone_question(Scripted(error=RuntimeError("429")), "And that?", HISTORY, 6) == "And that?"
    assert standalone_question(Scripted("   "), "And that?", HISTORY, 6) == "And that?"
    assert standalone_question(Scripted("x" * 1000), "And that?", HISTORY, 6) == "And that?"


def _chat(client, repo_id, question, history, mode="fast"):
    response = client.post(
        f"/api/repos/{repo_id}/chat",
        json={"question": question, "history": [{"role": t.role, "content": t.content} for t in history], "mode": mode},
    )
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_follow_up_is_searched_as_a_standalone_question(client, services):
    repo = _index(client)
    services.generator.rewrite_reply = "How does authenticate_user check the password?"
    events = _chat(client, repo["id"], "How does that one check it?", HISTORY)

    assert events[0] == {"type": "rewrite", "question": "How does authenticate_user check the password?"}
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert sources[0]["symbol"] == "authenticate_user"
    prompt = services.generator.calls[-1]["prompt"]
    assert "How does that one check it?" in prompt
    assert "this asks: How does authenticate_user check the password?" in prompt


def test_unchanged_question_sends_no_rewrite_event(client):
    repo = _index(client)
    events = _chat(client, repo["id"], "How does authenticate_user check the password?", HISTORY)
    assert all(e["type"] != "rewrite" for e in events)


def test_rewriting_can_be_turned_off(settings, fake_clone):
    generator = FakeGenerator()
    generator.rewrite_reply = "SHOULD NOT BE USED"
    off = replace(settings, rewrite_followups=False)
    services = build_services(off, embedder=FakeEmbedder(), generator=generator, clone=fake_clone)
    with TestClient(create_app(off, services)) as client:
        repo = _index(client)
        events = _chat(client, repo["id"], "How does that one check it?", HISTORY)
    assert all(e["type"] != "rewrite" for e in events)
    assert not getattr(generator, "rewrite_prompts", [])


def test_deep_mode_gets_the_standalone_question(client, services):
    repo = _index(client)
    services.generator.rewrite_reply = "How does authenticate_user check the password?"
    events = _chat(client, repo["id"], "How does that one check it?", HISTORY, mode="deep")
    assert events[0]["type"] == "rewrite"
    # Deep mode's seed search uses the standalone question, so it finds the function "that one" meant.
    sources = next(e for e in events if e["type"] == "sources")["sources"]
    assert sources[0]["symbol"] == "authenticate_user"
    # ...and the agent is told what the follow-up refers to.
    prompts = [c["prompt"] for c in services.generator.calls]
    assert any("this asks: How does authenticate_user check the password?" in p for p in prompts)
