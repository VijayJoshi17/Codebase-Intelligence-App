"""Central application settings, read once from the environment (and `.env`)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _list(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    # --- LLM provider ---
    gemini_api_key: str | None = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY") or None)
    generation_model: str = field(default_factory=lambda: os.environ.get("GENERATION_MODEL", "gemini-2.5-flash"))
    embedding_model: str = field(default_factory=lambda: os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001"))
    embedding_dimensions: int = field(default_factory=lambda: _int("EMBEDDING_DIMENSIONS", 768))
    embedding_batch_size: int = field(default_factory=lambda: _int("EMBEDDING_BATCH_SIZE", 64))

    # --- GitHub ---
    # Optional token so private repositories can be cloned. Never sent to the browser.
    github_token: str | None = field(default_factory=lambda: os.environ.get("GITHUB_TOKEN") or None)

    # --- Storage ---
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATA_DIR", "data")).resolve())

    # --- Ingestion / chunking ---
    max_file_bytes: int = field(default_factory=lambda: _int("MAX_FILE_BYTES", 200_000))
    max_chunk_chars: int = field(default_factory=lambda: _int("MAX_CHUNK_CHARS", 1500))

    # --- Retrieval ---
    top_k: int = field(default_factory=lambda: _int("TOP_K", 8))
    candidate_pool: int = field(default_factory=lambda: _int("CANDIDATE_POOL", 25))
    max_related_chunks: int = field(default_factory=lambda: _int("MAX_RELATED_CHUNKS", 3))
    history_turns: int = field(default_factory=lambda: _int("HISTORY_TURNS", 6))

    # --- HTTP ---
    cors_origins: list[str] = field(
        default_factory=lambda: _list("CORS_ORIGINS", ["http://localhost:5173", "http://127.0.0.1:5173"])
    )

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def graph_dir(self) -> Path:
        return self.data_dir / "graphs"

    @property
    def registry_file(self) -> Path:
        return self.data_dir / "repos.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
