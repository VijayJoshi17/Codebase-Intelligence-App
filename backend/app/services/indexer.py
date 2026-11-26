"""Indexing pipeline: clone -> scan -> chunk -> graphs -> embed -> store -> summarise communities.

Jobs run on a small thread pool so the HTTP request returns immediately; clients poll the
repo record for progress.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from app.core.config import Settings
from app.core.errors import AppError, RepoNotReady
from app.services.chunking import chunk_files
from app.services.cloning import ClonedRepo, cloned_repo
from app.services.community_summaries import summarize_communities
from app.services.graph import GraphStore, build_graph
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
        self.clone = clone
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

        record = self.registry.upsert(
            RepoRecord(
                id=ref.repo_id,
                owner=ref.owner,
                name=ref.name,
                url=ref.web_url,
                created_at=existing.created_at if existing else now_iso(),
            )
        )
        future = self.executor.submit(self._run, ref)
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
        self.registry.delete(repo_id)
        self.on_indexed(repo_id)

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    def _run(self, ref: RepoRef) -> None:
        repo_id = ref.repo_id
        try:
            self.registry.update(repo_id, status="cloning", message=None)
            with self.clone(ref, self.settings.github_token) as checkout:
                self._index_checkout(repo_id, ref.full_name, checkout)
        except AppError as exc:
            log.warning("Indexing %s failed: %s", ref.full_name, exc.message)
            self.registry.update(repo_id, status="failed", message=exc.message)
        except Exception as exc:  # noqa: BLE001 - surface any failure to the user
            log.exception("Indexing %s failed", ref.full_name)
            self.registry.update(repo_id, status="failed", message=f"{type(exc).__name__}: {exc}"[:500])
        finally:
            self.on_indexed(repo_id)

    def _index_checkout(self, repo_id: str, full_name: str, checkout: ClonedRepo) -> None:
        self.registry.update(repo_id, status="scanning", commit=checkout.commit, branch=checkout.branch)
        files = scan_files(checkout.path, self.settings.max_file_bytes)
        chunks = chunk_files(files, self.settings.max_chunk_chars)
        if not chunks:
            raise AppError("No supported source files were found in this repository.")

        graph = build_graph(files)
        self.graphs.save(repo_id, graph)
        kg = build_knowledge_graph(files, chunks, graph)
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
            progress_done=0,
            progress_total=len(chunks),
        )

        self.store.reset(repo_id)
        batch_size = max(1, self.settings.embedding_batch_size)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            embeddings = self.embedder.embed_documents([c.embedding_text() for c in batch])
            self.store.add(repo_id, batch, embeddings)
            self.registry.update(repo_id, persist=False, progress_done=start + len(batch))

        # GraphRAG: summarise the largest communities with the LLM and embed every summary.
        if self.knowledge:
            limit = self.settings.graph_summary_limit if self.generator else 0
            targets = min(limit, len(kg.communities))
            self.registry.update(repo_id, status="graphing", progress_done=0, progress_total=targets)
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

        self.registry.update(
            repo_id, status="ready", indexed_at=now_iso(), message=None, embedding_model=self.settings.embedding_id
        )
