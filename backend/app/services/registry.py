"""Persistent record of every indexed repository and its indexing status.

A repo is only ``ready`` after every chunk has been embedded and stored, so an indexing run
that crashes halfway is visible as ``failed`` instead of silently looking complete.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class RepoRecord:
    id: str
    owner: str
    name: str
    url: str
    status: str = "queued"  # queued | cloning | scanning | embedding | graphing | ready | failed
    message: str | None = None
    progress_done: int = 0
    progress_total: int = 0
    commit: str | None = None
    branch: str | None = None
    file_count: int = 0
    chunk_count: int = 0
    edge_count: int = 0
    symbol_count: int = 0
    call_count: int = 0
    community_count: int = 0
    languages: dict[str, int] = field(default_factory=dict)
    embedding_model: str | None = None  # Settings.embedding_id used to index this repo
    embeddings_reused: int = 0  # chunks whose embedding was kept from the previous index
    summaries_reused: int = 0  # module summaries kept from the previous index
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)
    indexed_at: str | None = None
    auto_update: bool = True  # re-index when the branch gets new commits (polling or webhook)
    last_checked_at: str | None = None  # when the remote branch was last checked for new commits

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def is_busy(self) -> bool:
        return self.status in {"queued", "cloning", "scanning", "embedding", "graphing"}

    @property
    def has_index(self) -> bool:
        """A complete index exists (from this or an earlier run), so it can answer while it updates."""
        return self.indexed_at is not None


class RepoRegistry:
    def __init__(self, file: Path):
        self.file = file
        self._lock = threading.RLock()
        self._records: dict[str, RepoRecord] = {}
        self._load()

    def _load(self, owner: bool = True) -> None:
        try:
            raw = json.loads(self.file.read_text())
        except (OSError, json.JSONDecodeError):
            return
        known = set(RepoRecord.__dataclass_fields__)
        records = {}
        for item in raw.get("repos", []):
            record = RepoRecord(**{k: v for k, v in item.items() if k in known})
            if owner and record.is_busy:  # the server stopped mid-index
                record.status, record.message = "failed", "Indexing was interrupted. Re-index to try again."
            records[record.id] = record
        self._records = records

    def refresh(self) -> None:
        """Re-read the file written by another process (the MCP server reads what the web app indexes).

        Unlike loading at startup, a repository that is being indexed keeps its status.
        """
        with self._lock:
            self._load(owner=False)

    def _save(self) -> None:
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"repos": [asdict(r) for r in self._records.values()]}, indent=2))
        tmp.replace(self.file)

    def list(self) -> list[RepoRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: r.updated_at, reverse=True)

    def get(self, repo_id: str) -> RepoRecord | None:
        with self._lock:
            return self._records.get(repo_id)

    def upsert(self, record: RepoRecord) -> RepoRecord:
        with self._lock:
            record.updated_at = now_iso()
            self._records[record.id] = record
            self._save()
            return record

    def update(self, repo_id: str, *, persist: bool = True, **changes) -> RepoRecord | None:
        with self._lock:
            record = self._records.get(repo_id)
            if not record:
                return None
            for key, value in changes.items():
                setattr(record, key, value)
            record.updated_at = now_iso()
            if persist:
                self._save()
            return record

    def delete(self, repo_id: str) -> None:
        with self._lock:
            if self._records.pop(repo_id, None):
                self._save()
