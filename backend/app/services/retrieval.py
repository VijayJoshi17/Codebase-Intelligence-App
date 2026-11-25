"""Hybrid retrieval: semantic (vector) + keyword (BM25), fused with reciprocal-rank fusion,
then expanded with the best chunk from files that import / are imported by the hits."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from app.core.config import Settings
from app.services.graph import GraphStore, related_files
from app.services.keyword_search import BM25Index
from app.services.llm import Embedder
from app.services.vector_store import StoredChunk, VectorStore

RRF_K = 60


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: StoredChunk
    match: str  # semantic | keyword | hybrid | related
    similarity: float | None  # cosine similarity when known


class _KeywordCache:
    def __init__(self, store: VectorStore):
        self.store = store
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[int, BM25Index, dict[str, StoredChunk]]] = {}

    def get(self, repo_id: str) -> tuple[BM25Index, dict[str, StoredChunk]]:
        count = self.store.count(repo_id)
        with self._lock:
            entry = self._entries.get(repo_id)
            if entry and entry[0] == count:
                return entry[1], entry[2]
        chunks = self.store.all_chunks(repo_id)
        by_id = {c.id: c for c in chunks}
        index = BM25Index([c.id for c in chunks], [f"{c.path} {c.symbol or ''} {c.text}" for c in chunks])
        with self._lock:
            self._entries[repo_id] = (count, index, by_id)
        return index, by_id

    def invalidate(self, repo_id: str) -> None:
        with self._lock:
            self._entries.pop(repo_id, None)


class Retriever:
    def __init__(self, settings: Settings, store: VectorStore, graphs: GraphStore, embedder: Embedder):
        self.settings = settings
        self.store = store
        self.graphs = graphs
        self.embedder = embedder
        self.keyword_cache = _KeywordCache(store)

    def invalidate(self, repo_id: str) -> None:
        self.keyword_cache.invalidate(repo_id)

    def retrieve(self, repo_id: str, question: str) -> list[RetrievedChunk]:
        pool = self.settings.candidate_pool
        query_embedding = self.embedder.embed_query(question)

        semantic = self.store.query(repo_id, query_embedding, pool)
        bm25, by_id = self.keyword_cache.get(repo_id)
        keyword = bm25.search(question, pool)

        fused: dict[str, float] = {}
        for rank, (chunk, _sim) in enumerate(semantic):
            fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, (chunk_id, _score) in enumerate(keyword):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        similarity = {chunk.id: sim for chunk, sim in semantic}
        semantic_ids = set(similarity)
        keyword_ids = {chunk_id for chunk_id, _ in keyword}
        chunks_by_id = {**by_id, **{chunk.id: chunk for chunk, _ in semantic}}

        top_ids = sorted(fused, key=fused.get, reverse=True)[: self.settings.top_k]
        results = []
        for chunk_id in top_ids:
            if chunk_id not in chunks_by_id:
                continue
            in_sem, in_kw = chunk_id in semantic_ids, chunk_id in keyword_ids
            match = "hybrid" if in_sem and in_kw else ("semantic" if in_sem else "keyword")
            results.append(RetrievedChunk(chunks_by_id[chunk_id], match, similarity.get(chunk_id)))

        results.extend(self._related(repo_id, query_embedding, results))
        return results

    def _related(self, repo_id: str, embedding: list[float], hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        limit = self.settings.max_related_chunks
        if limit <= 0 or not hits:
            return []
        hit_paths = list(dict.fromkeys(r.chunk.path for r in hits))
        related = related_files(hit_paths, self.graphs.load(repo_id), depth=1)[:50]
        if not related:
            return []
        extra: list[RetrievedChunk] = []
        seen_paths: set[str] = set()
        for chunk, sim in self.store.query(repo_id, embedding, limit * 4, paths=related):
            if chunk.path in seen_paths:
                continue
            seen_paths.add(chunk.path)
            extra.append(RetrievedChunk(chunk, "related", sim))
            if len(extra) >= limit:
                break
        return extra
