import json
from dataclasses import replace

from fastapi.testclient import TestClient

from app.main import create_app
from app.services.container import build_services
from app.services.conversation import SearchPlan, plan_search, standalone_question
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


# -- one call for rewrite + expansion -----------------------------------------


def test_plan_search_without_history_makes_no_call():
    model = Scripted("unused")
    assert plan_search(model, "What is this?", [], 6) == SearchPlan("What is this?", None)
    assert model.calls == []


def test_plan_search_rewrite_only_uses_the_rewrite_prompt():
    model = Scripted("How does authenticate_user hash it?")
    plan = plan_search(model, "How does it hash it?", HISTORY, 6, expand=False)
    assert plan == SearchPlan("How does authenticate_user hash it?", None)
    assert model.calls[0]["system"].startswith("You rewrite follow-up questions")


def test_plan_search_does_both_in_one_call():
    model = Scripted(
        "<think>auth</think>\n",
        "Question: How does authenticate_user hash it?\n",
        "Terms: hash_password, bcrypt pkg/core.py",
    )
    plan = plan_search(model, "How does it hash it?", HISTORY, 6, language_hint="python")
    assert plan == SearchPlan("How does authenticate_user hash it?", "hash_password bcrypt pkg/core.py")
    assert len(model.calls) == 1
    assert model.calls[0]["system"].startswith("You prepare a search")
    assert "mostly python" in model.calls[0]["prompt"] and "pkg/core.py:6-8" in model.calls[0]["prompt"]


def test_plan_search_fallbacks():
    # No usable terms line: the retriever will expand on its own.
    assert plan_search(Scripted("Question: How does authenticate_user hash it?"), "q", HISTORY, 6).terms is None
    # Unparseable reply: the question as asked, terms left to the retriever.
    assert plan_search(Scripted("I think you mean the hash."), "And that?", HISTORY, 6) == SearchPlan("And that?", None)
    # The call fails: no second call for expansion.
    assert plan_search(Scripted(error=RuntimeError("429")), "And that?", HISTORY, 6) == SearchPlan("And that?", "")


def test_follow_up_with_expansion_costs_one_extra_call(client, services):
    repo = _index(client)
    services.generator.plan_reply = (
        "Question: How does authenticate_user check the password?\nTerms: authenticate_user slugify"
    )
    services.settings = replace(services.settings, expand_queries=True)
    services.retriever.settings = replace(services.retriever.settings, expand_queries=True)

    class NoExpander:
        def expand(self, question, hint=""):
            raise AssertionError("the retriever should use the planned terms, not expand again")

    services.retriever.expander = NoExpander()
    services.generator.calls.clear()
    events = _chat(client, repo["id"], "How does that one check it?", HISTORY)

    assert events[0] == {"type": "rewrite", "question": "How does authenticate_user check the password?"}
    sources = next(e for e in events if e["type"] == "sources")
    assert sources["expansion"] == "authenticate_user slugify"
    assert sources["sources"][0]["symbol"] == "authenticate_user"
    assert len(services.generator.plan_prompts) == 1  # one planning call...
    assert len(services.generator.calls) == 1  # ...plus the answer
    assert not getattr(services.generator, "rewrite_prompts", [])
