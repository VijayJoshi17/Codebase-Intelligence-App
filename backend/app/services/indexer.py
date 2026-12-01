"""Indexing pipeline: clone -> scan -> chunk -> graphs -> embed -> store -> summarise communities.

Re-indexing is incremental: chunks whose content didn't change keep their embedding and modules
whose files didn't change keep their LLM summary, so only new or edited code costs model calls.
New embeddings are computed before the previous index is replaced, so a failure part-way leaves
it usable.

Jobs run on a small thread pool so the HTTP request returns immediately; clients poll the
repo record for progress.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from app.core.config import Settings
from app.core.errors import AppError, RepoNotReady
from app.services.chunking import chunk_files
from app.services.cloning import ClonedRepo, cloned_repo
from app.services.community_summaries import community_fingerprint, reuse_summaries, summarize_communities
from app.services.graph import GraphStore, build_graph
from app.services.history import HistoryStore, collect_history
from app.services.knowledge_graph import KnowledgeGraphStore, build_knowledge_graph
from app.services.llm import Embedder, Generator
from app.services.registry import RepoRecord, RepoRegistry, now_iso
from app.services.repo_url import RepoRef, parse_repo_url
from app.services.scanner import scan_files
from app.services.vector_store import VectorStore

log = logging.getLogger(__name__)


class Indexer:
    def __init__(
        self,
        settings: Settings,
        registry: RepoRegistry,
        store: VectorStore,
        graphs: GraphStore,
        embedder: Embedder,
        generator: Generator | None = None,
        knowledge: KnowledgeGraphStore | None = None,
        clone: Callable = cloned_repo,
        histories: HistoryStore | None = None,
        on_indexed: Callable[[str], None] | None = None,
        max_workers: int = 2,
    ):
        self.settings = settings
        self.registry = registry
        self.store = store
        self.graphs = graphs
        self.embedder = embedder
        self.generator = generator
        self.knowledge = knowledge
        # The real clone fetches enough commits for the history window; test clones are left as given.
        depth = max(1, settings.git_history_commits)
        self.clone = functools.partial(cloned_repo, depth=depth) if clone is cloned_repo else clone
        self.histories = histories
        self.on_indexed = on_indexed or (lambda _repo_id: None)
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="indexer")

    # ------------------------------------------------------------------
    def submit(self, url: str, force: bool = False, wait: bool = False) -> RepoRecord:
        ref = parse_repo_url(url)
        existing = self.registry.get(ref.repo_id)
        if existing and existing.is_busy:
            return existing
        same_embeddings = existing is not None and existing.embedding_model in (None, self.settings.embedding_id)
        if existing and existing.status == "ready" and same_embeddings and not force:
            return existing  # already indexed: no need to clone again

        # Embeddings in the current index can be re-used only if they came from the same model.
        previous_embeddings = existing.embedding_model if existing else None
        if existing and existing.has_index:
            # Re-indexing: the current index keeps answering until the new one is swapped in, so
            # the record keeps its commit and stats and only its progress starts over.
            record = self.registry.upsert(
                dataclasses.replace(existing, status="queued", message=None, progress_done=0, progress_total=0)
            )
        else:
            record = self.registry.upsert(
                RepoRecord(
                    id=ref.repo_id,
                    owner=ref.owner,
                    name=ref.name,
                    url=ref.web_url,
                    created_at=existing.created_at if existing else now_iso(),
                    auto_update=existing.auto_update if existing else True,
                )
            )
        future = self.executor.submit(self._run, ref, previous_embeddings)
        if wait:
            future.result()
            return self.registry.get(ref.repo_id) or record
        return record

    def delete(self, repo_id: str) -> None:
        record = self.registry.get(repo_id)
        if record and record.is_busy:
            raise RepoNotReady("Repository is being indexed; wait for it to finish before deleting it.")
        self.store.reset(repo_id)
        self.graphs.delete(repo_id)
        if self.knowledge:
            self.knowledge.delete(repo_id)
        if self.histories:
            self.histories.delete(repo_id)
        self.registry.delete(repo_id)
        self.on_indexed(repo_id)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    def _run(self, ref: RepoRef, previous_embeddings: str | None = None) -> None:
        repo_id = ref.repo_id
        try:
            self.registry.update(repo_id, status="cloning", message=None)
            with self.clone(ref, self.settings.github_token) as checkout:
                self._index_checkout(repo_id, ref.full_name, checkout, previous_embeddings)
        except AppError as exc:
            log.warning("Indexing %s failed: %s", ref.full_name, exc.message)
            self.registry.update(repo_id, status="failed", message=exc.message)
        except Exception as exc:  # noqa: BLE001 - surface any failure to the user
            log.exception("Indexing %s failed", ref.full_name)
            self.registry.update(repo_id, status="failed", message=f"{type(exc).__name__}: {exc}"[:500])
        finally:
            self.on_indexed(repo_id)

    def _index_checkout(
        self, repo_id: str, full_name: str, checkout: ClonedRepo, previous_embeddings: str | None = None
    ) -> None:
        self.registry.update(repo_id, status="scanning")
        files = scan_files(checkout.path, self.settings.max_file_bytes)
        chunks = chunk_files(files, self.settings.max_chunk_chars)
        if not chunks:
            raise AppError("No supported source files were found in this repository.")

        graph = build_graph(files)
        kg = build_knowledge_graph(files, chunks, graph)
        history = None
        if self.histories and self.settings.git_history_commits > 0:
            # Best-effort while the checkout exists; it's saved with the rest of the index below.
            try:
                history = collect_history(
                    checkout.path, sorted({s.path for s in kg.symbols.values()}), self.settings.git_history_commits
                )
            except Exception as exc:  # noqa: BLE001 - history is optional
                log.warning("Collecting git history for %s failed: %s", full_name, exc)
        file_hashes = {f.path: hashlib.sha256(f.content.encode("utf-8", errors="replace")).hexdigest() for f in files}
        for community in kg.communities:
            community.fingerprint = community_fingerprint(community.files, file_hashes)

        # Incremental re-indexing: chunks whose content is unchanged keep their embedding, so only
        # new or edited code is embedded. Only valid if the old index used the same embedding model.
        reusable = (
            self.store.embeddings_by_fingerprint(repo_id) if previous_embeddings == self.settings.embedding_id else {}
        )
        vectors: list[list[float] | None] = [reusable.get(c.fingerprint) for c in chunks]
        todo = [i for i, v in enumerate(vectors) if v is None]
        languages = Counter(f.language for f in files)
        self.registry.update(
            repo_id,
            status="embedding",
            file_count=len(files),
            chunk_count=len(chunks),
            edge_count=sum(len(edges["imports"]) for edges in graph.values()),
            languages=dict(languages.most_common()),
            symbol_count=len(kg.symbols),
            call_count=len(kg.calls),
            community_count=len(kg.communities),
            embeddings_reused=len(chunks) - len(todo),
            summaries_reused=0,
            progress_done=0,
            progress_total=len(todo),
        )

        # Embed what's new while the previous index stays intact, then swap it in at once: a failure
        # here (Ollama stopped, rate limit) leaves the old index usable.
        batch_size = max(1, self.settings.embedding_batch_size)
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            embedded = self.embedder.embed_documents([chunks[i].embedding_text() for i in batch])
            for i, vector in zip(batch, embedded, strict=True):
                vectors[i] = vector
            self.registry.update(repo_id, persist=False, progress_done=start + len(batch))
        self.store.replace(repo_id, chunks, vectors)
        self.graphs.save(repo_id, graph)
        if self.histories:
            self.histories.save(repo_id, history)

        # GraphRAG: summarise the largest communities with the LLM and embed every summary.
        # Modules whose files didn't change keep their previous summary (no LLM call).
        if self.knowledge:
            same_model = previous_embeddings == self.settings.embedding_id
            reused = reuse_summaries(kg, self.knowledge.load(repo_id), keep_embeddings=same_model)
            limit = self.settings.graph_summary_limit if self.generator else 0
            largest = [c for c in kg.communities if c.files][: max(0, limit)]
            targets = sum(1 for c in largest if not c.generated)
            self.registry.update(
                repo_id, status="graphing", progress_done=0, progress_total=targets, summaries_reused=reused
            )
            summarize_communities(
                kg,
                chunks,
                full_name,
                self.generator,
                self.embedder,
                limit,
                on_progress=lambda done, _total: self.registry.update(repo_id, persist=False, progress_done=done),
            )
            self.knowledge.save(repo_id, kg)

        # The commit is recorded only now: until here, the previous index (and its commit) is what answers.
        self.registry.update(
            repo_id,
            status="ready",
            indexed_at=now_iso(),
            message=None,
            embedding_model=self.settings.embedding_id,
            commit=checkout.commit,
            branch=checkout.branch,
        )
