"""Re-indexing re-uses embeddings and module summaries for content that didn't change."""

from dataclasses import replace

from app.services.chunking import Chunk, chunk_fingerprint
from tests.conftest import FakeEmbedder, wait_for_status

URL = "https://github.com/acme/sample"


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []
        self.fail = False

    def embed_documents(self, texts):
        if self.fail:
            raise RuntimeError("embedding server went away")
        self.embedded.extend(texts)
        return super().embed_documents(texts)


def _reindex(client, force=True):
    response = client.post("/api/repos", json={"url": URL, "force": force})
    assert response.status_code == 202, response.text
    return wait_for_status(client, response.json()["id"])


def _use(services, embedder):
    services.indexer.embedder = embedder


def _chunk_texts(embedded: list[str]) -> list[str]:
    return [t for t in embedded if t.startswith("File: ")]  # community summaries are embedded too


def test_fingerprint_ignores_line_numbers_but_not_content():
    a = Chunk("a.py:1-3", "a.py", "python", 1, 3, "def f():\n    return 1", "function", "f", "def f():")
    moved = replace(a, id="a.py:11-13", start_line=11, end_line=13)
    edited = replace(a, text="def f():\n    return 2")
    assert a.fingerprint == moved.fingerprint != edited.fingerprint
    assert a.fingerprint == chunk_fingerprint("a.py", "function", "f", "def f():", a.text)


def test_unchanged_reindex_embeds_nothing_and_keeps_summaries(client, services):
    embedder = CountingEmbedder()
    _use(services, embedder)
    first = _reindex(client, force=False)
    assert first["status"] == "ready" and first["embeddings_reused"] == 0
    assert len(_chunk_texts(embedder.embedded)) == first["chunk_count"]
    summaries_before = len(services.generator.summary_prompts)
    assert summaries_before > 0

    embedder.embedded.clear()
    second = _reindex(client)
    assert second["status"] == "ready"
    assert second["embeddings_reused"] == second["chunk_count"]
    assert _chunk_texts(embedder.embedded) == []  # nothing re-embedded
    assert len(services.generator.summary_prompts) == summaries_before  # no new LLM summaries
    assert second["summaries_reused"] > 0

    hits = services.retriever.search(second["id"], "How does authenticate_user check the password?", 3)
    assert hits[0].chunk.symbol == "authenticate_user"  # the swapped-in index still answers


def test_only_changed_code_is_embedded(client, services, sample_repo):
    embedder = CountingEmbedder()
    _use(services, embedder)
    first = _reindex(client, force=False)

    # Edit one function, and push another down by adding lines above it.
    core = sample_repo / "pkg" / "core.py"
    core.write_text(core.read_text().replace("return slugify(name) == password", "return slugify(name) != password"))
    utils = sample_repo / "pkg" / "utils.py"
    utils.write_text("# a new comment\n# and another\n\n" + utils.read_text())

    embedder.embedded.clear()
    second = _reindex(client)
    embedded = _chunk_texts(embedder.embedded)
    assert any("authenticate_user" in t and "!=" in t for t in embedded)  # the edited function
    assert not any("def slugify" in t for t in embedded)  # moved, unchanged: re-used
    assert 0 < len(embedded) < first["chunk_count"]
    assert second["embeddings_reused"] == second["chunk_count"] - len(embedded)

    chunks = services.store.all_chunks(second["id"], path="pkg/utils.py")
    slugify = next(c for c in chunks if c.symbol == "slugify")
    assert slugify.start_line == 4  # line numbers are the new ones


def test_failed_reindex_keeps_the_previous_index(client, services, sample_repo):
    embedder = CountingEmbedder()
    _use(services, embedder)
    first = _reindex(client, force=False)
    count = services.store.count(first["id"])

    (sample_repo / "pkg" / "new.py").write_text("def brand_new():\n    return 42\n")
    embedder.fail = True
    failed = _reindex(client)
    assert failed["status"] == "failed" and "went away" in failed["message"]
    assert services.store.count(first["id"]) == count  # old chunks still searchable
    assert services.retriever.search(first["id"], "authenticate_user password", 3)


def test_switching_embedding_models_re_embeds_everything(client, services):
    embedder = CountingEmbedder()
    _use(services, embedder)
    first = _reindex(client, force=False)

    services.indexer.settings = replace(services.indexer.settings, embedding_model_override="other-embedder")
    embedder.embedded.clear()
    second = _reindex(client)
    assert second["embeddings_reused"] == 0
    assert len(_chunk_texts(embedder.embedded)) == first["chunk_count"]
    assert second["summaries_reused"] > 0  # summary text doesn't depend on the embedding model
