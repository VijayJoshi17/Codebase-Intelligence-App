"""Request / response models for the HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.services.registry import RepoRecord


class IndexRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=300, examples=["https://github.com/tiangolo/typer"])
    force: bool = False


class RepoOut(BaseModel):
    id: str
    owner: str
    name: str
    full_name: str
    url: str
    status: str
    message: str | None
    progress_done: int
    progress_total: int
    commit: str | None
    branch: str | None
    file_count: int
    chunk_count: int
    edge_count: int
    symbol_count: int
    call_count: int
    community_count: int
    languages: dict[str, int]
    embedding_model: str | None
    embeddings_reused: int = 0
    summaries_reused: int = 0
    needs_reindex: bool = False
    created_at: str
    updated_at: str
    indexed_at: str | None
    auto_update: bool = True
    last_checked_at: str | None = None
    # Being re-indexed while its current index keeps answering.
    updating: bool = False

    @classmethod
    def from_record(cls, record: RepoRecord, embedding_id: str | None = None) -> RepoOut:
        stale = bool(embedding_id and record.embedding_model and record.embedding_model != embedding_id)
        return cls(
            full_name=record.full_name,
            needs_reindex=stale,
            updating=record.is_busy and record.has_index,
            **record.__dict__,
        )


class HealthOut(BaseModel):
    status: Literal["ok"] = "ok"
    provider: str
    llm_configured: bool
    llm_message: str | None
    generation_model: str
    embedding_model: str


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=20_000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    # fast: one GraphRAG retrieval pass. deep: an agent researches with tools first (slower).
    mode: Literal["fast", "deep"] = "fast"
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)


class ImpactRequest(BaseModel):
    """A change to analyse: a pasted unified diff, or a GitHub pull request URL of this repository."""

    diff: str | None = Field(None, max_length=2_000_000)
    pr_url: str | None = Field(None, max_length=300)
    # How many levels of callers to follow (1 = only code that calls the change directly).
    max_depth: int = Field(3, ge=1, le=6)
    # Also stream a plain-language review from the model after the report.
    explain: bool = False

    @model_validator(mode="after")
    def _one_source(self) -> ImpactRequest:
        if not (self.diff and self.diff.strip()) and not (self.pr_url and self.pr_url.strip()):
            raise ValueError("Provide a diff or a pr_url.")
        return self


class GuideRequest(BaseModel):
    # Write a new guide even if one was already written for the indexed commit.
    refresh: bool = False


class RepoUpdate(BaseModel):
    auto_update: bool


class SourceOut(BaseModel):
    id: str
    path: str
    language: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    match: str
    similarity: float | None
    note: str | None
    snippet: str
    url: str


class FileOut(BaseModel):
    path: str
    language: str
    chunk_count: int


class ChunkOut(BaseModel):
    id: str
    path: str
    language: str
    start_line: int
    end_line: int
    kind: str
    symbol: str | None
    text: str


class GraphNode(BaseModel):
    id: str
    label: str
    language: str | None
    directory: str
    imports: int
    imported_by: int
    module: int | None


class GraphEdge(BaseModel):
    source: str
    target: str


class ModuleOut(BaseModel):
    """A community from the knowledge graph, with its summary."""

    id: int
    title: str
    summary: str
    files: list[str]
    key_symbols: list[str]
    generated: bool


class GraphOut(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    total_files: int
    modules: list[ModuleOut]
