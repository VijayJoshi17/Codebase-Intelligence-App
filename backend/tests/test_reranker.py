from dataclasses import replace

from app.services import retrieval
from app.services.reranker import get_reranker, rerank_text, weight_bonus
from tests.test_api import _index


class FakeCrossEncoder:
    """Scores a chunk by whether it mentions the word "slugify" (the test repo's helper)."""

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, documents))
        if self.fail:
            raise RuntimeError("model crashed")
        return [5.0 if "def slugify" in doc else -5.0 for doc in documents]


def test_reranker_names():
    assert get_reranker("none") is None and get_reranker("") is None
    assert get_reranker("not-a-model") is None
    assert get_reranker("minilm") is get_reranker("MiniLM")  # cached, case-insensitive, nothing loaded yet


def test_rerank_text_and_weights():
    text = rerank_text("File: a.py · lines 1-3 (method C.m)", "class C › def m(self)", "return 1")
    assert text.splitlines()[:2] == ["File: a.py · lines 1-3 (method C.m)", "In: class C › def m(self)"]
    assert weight_bonus(1.0) == 0.0 and weight_bonus(0.5) < 0


def test_reranker_reorders_hybrid_results(client, services, monkeypatch):
    repo = _index(client)
    question = "How does authenticate_user check the password?"
    before = services.retriever.search(repo["id"], question, 5)
    assert before[0].chunk.symbol != "slugify"

    fake = FakeCrossEncoder()
    monkeypatch.setattr(retrieval, "get_reranker", lambda name: fake)
    services.retriever.settings = replace(services.retriever.settings, reranker="fake")
    after = services.retriever.search(repo["id"], question, 5)
    assert after[0].chunk.symbol == "slugify"  # the cross-encoder's favourite now comes first
    assert fake.calls and fake.calls[0][0] == question
    assert {r.chunk.id for r in after} <= {r.chunk.id for r in before} | {after[0].chunk.id}


def test_reranker_failure_keeps_hybrid_order(client, services, monkeypatch):
    repo = _index(client)
    question = "How does authenticate_user check the password?"
    before = [r.chunk.id for r in services.retriever.search(repo["id"], question, 5)]
    monkeypatch.setattr(retrieval, "get_reranker", lambda name: FakeCrossEncoder(fail=True))
    services.retriever.settings = replace(services.retriever.settings, reranker="fake")
    assert [r.chunk.id for r in services.retriever.search(repo["id"], question, 5)] == before
