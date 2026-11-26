"""ChromaDB persistence for chunks, using cosine distance."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.services.chunking import Chunk, chunk_fingerprint


@dataclass(frozen=True)
class StoredChunk:
    id: str
    path: str
    language: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    text: str
    context: str | None = None  # enclosing class and signature (see Chunk.context)

    def header(self) -> str:
        label = f" ({self.kind} {self.symbol})" if self.symbol else ""
        return f"File: {self.path} · lines {self.start_line}-{self.end_line}{label}"


def _to_metadata(chunk: Chunk) -> dict:
    meta = {
        "path": chunk.path,
        "language": chunk.language,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "kind": chunk.kind,
    }
    if chunk.symbol:
        meta["symbol"] = chunk.symbol
    if chunk.context:
        meta["context"] = chunk.context
    return meta


def _from_record(chunk_id: str, meta: dict, document: str) -> StoredChunk:
    return StoredChunk(
        id=chunk_id,
        path=meta["path"],
        language=meta.get("language", "plaintext"),
        start_line=int(meta.get("start_line", 1)),
        end_line=int(meta.get("end_line", 1)),
        kind=meta.get("kind", "code"),
        symbol=meta.get("symbol"),
        text=document,
        context=meta.get("context"),
    )


class VectorStore:
    """Thread-safe wrapper around a single shared ChromaDB persistent client."""

    def __init__(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self._lock = threading.Lock()

    def _collection(self, repo_id: str):
        return self._client.get_or_create_collection(name=repo_id, metadata={"hnsw:space": "cosine"})

    def reset(self, repo_id: str) -> None:
        with self._lock:
            try:
                self._client.delete_collection(name=repo_id)
            except Exception:  # noqa: BLE001 - chroma raises different types across versions
                pass

    def add(self, repo_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        with self._lock:
            self._collection(repo_id).upsert(
                ids=[c.id for c in chunks],
                documents=[c.text for c in chunks],
                embeddings=embeddings,
                metadatas=[_to_metadata(c) for c in chunks],
            )

    def replace(self, repo_id: str, chunks: list[Chunk], embeddings: list[list[float]], batch: int = 1000) -> None:
        """Swap a repo's chunks for a new set in one step (used once every embedding is ready)."""
        with self._lock:
            try:
                self._client.delete_collection(name=repo_id)
            except Exception:  # noqa: BLE001 - chroma raises different types across versions
                pass
            collection = self._collection(repo_id)
            for start in range(0, len(chunks), batch):
                part = chunks[start : start + batch]
                collection.add(
                    ids=[c.id for c in part],
                    documents=[c.text for c in part],
                    embeddings=embeddings[start : start + batch],
                    metadatas=[_to_metadata(c) for c in part],
                )

    def embeddings_by_fingerprint(self, repo_id: str) -> dict[str, list[float]]:
        """Existing embeddings keyed by chunk content (see ``chunk_fingerprint``), for re-indexing."""
        with self._lock:
            try:
                collection = self._client.get_collection(name=repo_id)
            except Exception:  # noqa: BLE001 - not indexed yet
                return {}
            result = collection.get(include=["documents", "metadatas", "embeddings"])
        out: dict[str, list[float]] = {}
        embeddings = result.get("embeddings")
        if embeddings is None:
            return out
        for meta, doc, vector in zip(result["metadatas"], result["documents"], embeddings, strict=True):
            if meta is None or doc is None or vector is None:
                continue
            key = chunk_fingerprint(
                meta.get("path", ""), meta.get("kind", "code"), meta.get("symbol"), meta.get("context"), doc
            )
            out[key] = [float(x) for x in vector]
        return out

    def count(self, repo_id: str) -> int:
        return self._collection(repo_id).count()

    def query(
        self, repo_id: str, embedding: list[float], limit: int, paths: list[str] | None = None
    ) -> list[tuple[StoredChunk, float]]:
        """Return (chunk, cosine similarity) pairs, best first."""
        collection = self._collection(repo_id)
        total = collection.count()
        if total == 0 or limit <= 0:
            return []
        kwargs = {"where": {"path": {"$in": paths}}} if paths else {}
        result = collection.query(
            query_embeddings=[embedding],
            n_results=min(limit, total),
            include=["documents", "metadatas", "distances"],
            **kwargs,
        )
        return [
            (_from_record(cid, meta, doc), 1.0 - float(dist))
            for cid, meta, doc, dist in zip(
                result["ids"][0], result["metadatas"][0], result["documents"][0], result["distances"][0], strict=True
            )
        ]

    def all_chunks(self, repo_id: str, path: str | None = None) -> list[StoredChunk]:
        kwargs = {"where": {"path": path}} if path else {}
        result = self._collection(repo_id).get(include=["documents", "metadatas"], **kwargs)
        chunks = [
            _from_record(cid, meta, doc)
            for cid, meta, doc in zip(result["ids"], result["metadatas"], result["documents"], strict=True)
        ]
        chunks.sort(key=lambda c: (c.path, c.start_line))
        return chunks
