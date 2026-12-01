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


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _list(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


DEFAULT_MODELS = {
    "gemini": {"generation": "gemini-2.5-flash", "embedding": "gemini-embedding-001"},
    "ollama": {"generation": "qwen2.5-coder:7b", "embedding": "nomic-embed-text"},
    # Any OpenAI-compatible chat API (OpenRouter, Groq, Cerebras, LM Studio...). Embeddings come
    # from the local Ollama server, since most of these services don't offer them.
    "openai": {"generation": "google/gemma-4-31b-it:free", "embedding": "nomic-embed-text"},
}

PROVIDERS = set(DEFAULT_MODELS)


@dataclass(frozen=True)
class Settings:
    # --- LLM provider ---
    # "auto" uses Gemini when GEMINI_API_KEY is set, an OpenAI-compatible API when OPENAI_API_KEY
    # is set, otherwise a local Ollama server.
    llm_provider: str = field(default_factory=lambda: os.environ.get("LLM_PROVIDER", "auto").strip().lower())
    gemini_api_key: str | None = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY") or None)
    # Empty means "use the provider's default" (see DEFAULT_MODELS).
    generation_model_override: str | None = field(default_factory=lambda: os.environ.get("GENERATION_MODEL") or None)
    embedding_model_override: str | None = field(default_factory=lambda: os.environ.get("EMBEDDING_MODEL") or None)
    embedding_dimensions: int = field(default_factory=lambda: _int("EMBEDDING_DIMENSIONS", 768))  # Gemini only
    embedding_batch_size: int = field(default_factory=lambda: _int("EMBEDDING_BATCH_SIZE", 64))

    # --- OpenAI-compatible chat API (LLM_PROVIDER=openai) ---
    # OPENROUTER_API_KEY is accepted too, since the default base URL is OpenRouter's.
    openai_api_key: str | None = field(
        default_factory=lambda: os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or None
    )
    openai_base_url: str = field(
        default_factory=lambda: os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
    )
    openai_timeout: int = field(default_factory=lambda: _int("OPENAI_TIMEOUT", 180))
    # Models tried in order when the main one is rate-limited (429) or failing; on OpenRouter keep
    # them ":free". OPENROUTER_FALLBACK_MODELS works too.
    openai_fallback_models: list[str] = field(
        default_factory=lambda: _list("OPENAI_FALLBACK_MODELS", _list("OPENROUTER_FALLBACK_MODELS", []))
    )
    # When every model is rate-limited, wait for the API's Retry-After if it's at most this long;
    # otherwise report the rate limit straight away instead of retrying blindly.
    rate_limit_max_wait: float = field(default_factory=lambda: _float("RATE_LIMIT_MAX_WAIT", 10.0))

    # --- Ollama (local models) ---
    ollama_base_url: str = field(
        default_factory=lambda: os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_num_ctx: int = field(default_factory=lambda: _int("OLLAMA_NUM_CTX", 8192))
    ollama_keep_alive: str = field(default_factory=lambda: os.environ.get("OLLAMA_KEEP_ALIVE", "30m"))
    ollama_timeout: int = field(default_factory=lambda: _int("OLLAMA_TIMEOUT", 600))
    # Thinking models (qwen3, deepseek-r1): "false" skips the reasoning pass, which is much faster
    # on CPU; "true" forces it. Unset leaves the model's default.
    ollama_think: str = field(default_factory=lambda: os.environ.get("OLLAMA_THINK", "").strip().lower())

    # --- GitHub ---
    # Optional token so private repositories can be cloned. Never sent to the browser.
    github_token: str | None = field(default_factory=lambda: os.environ.get("GITHUB_TOKEN") or None)

    # --- Storage ---
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("DATA_DIR", "data")).resolve())

    # --- Ingestion / chunking ---
    max_file_bytes: int = field(default_factory=lambda: _int("MAX_FILE_BYTES", 200_000))
    # Git history kept per repository (commit messages and who last changed each line), so answers
    # can say why code is the way it is. The clone fetches this many commits; 0 turns it off.
    git_history_commits: int = field(default_factory=lambda: _int("GIT_HISTORY_COMMITS", 300))
    # Check indexed repositories for new commits this often and re-index them (0 turns polling off).
    auto_update_minutes: int = field(default_factory=lambda: _int("AUTO_UPDATE_MINUTES", 30))
    # Secret of a GitHub push webhook pointed at /api/webhooks/github (the endpoint is off without it).
    github_webhook_secret: str | None = field(default_factory=lambda: os.environ.get("GITHUB_WEBHOOK_SECRET") or None)
    max_chunk_chars: int = field(default_factory=lambda: _int("MAX_CHUNK_CHARS", 1500))

    # --- Retrieval ---
    top_k: int = field(default_factory=lambda: _int("TOP_K", 8))
    candidate_pool: int = field(default_factory=lambda: _int("CANDIDATE_POOL", 25))
    # Cross-encoder that re-orders the fused candidates: none | minilm | mxbai | jina | bge
    # (see app/services/reranker.py). Downloaded from Hugging Face on first use.
    reranker: str = field(default_factory=lambda: os.environ.get("RERANKER", "none").strip().lower())
    rerank_pool: int = field(default_factory=lambda: _int("RERANK_POOL", 25))
    # Query expansion: the model guesses identifiers the answering code likely contains, which are
    # searched along with the question. One extra model call per question.
    expand_queries: bool = field(
        default_factory=lambda: os.environ.get("EXPAND_QUERIES", "true").strip().lower() not in {"0", "false", "no"}
    )
    max_related_chunks: int = field(default_factory=lambda: _int("MAX_RELATED_CHUNKS", 2))
    # Score multiplier for tests, docs and examples when the question isn't about them (1.0 = off).
    secondary_file_weight: float = field(default_factory=lambda: _float("SECONDARY_FILE_WEIGHT", 0.5))
    # Score multiplier for type-definition files (types/, *.d.ts, *.pyi) unless the question is about types.
    type_file_weight: float = field(default_factory=lambda: _float("TYPE_FILE_WEIGHT", 0.5))

    # --- GraphRAG ---
    # Local search: chunks of symbols named in the question and their callers/callees.
    max_graph_chunks: int = field(default_factory=lambda: _int("MAX_GRAPH_CHUNKS", 4))
    # Repo map (broad questions): central files' code added to the results, and files in the map.
    repo_map_chunks: int = field(default_factory=lambda: _int("REPO_MAP_CHUNKS", 4))
    repo_map_files: int = field(default_factory=lambda: _int("REPO_MAP_FILES", 12))
    # Global search: community (module) summaries added to the prompt.
    community_top_k: int = field(default_factory=lambda: _int("COMMUNITY_TOP_K", 3))
    community_top_k_broad: int = field(default_factory=lambda: _int("COMMUNITY_TOP_K_BROAD", 8))
    # How many communities get an LLM-written summary at index time (0 disables; the rest
    # keep a structural summary built from their files and symbols).
    graph_summary_limit: int = field(default_factory=lambda: _int("GRAPH_SUMMARY_LIMIT", 24))
    history_turns: int = field(default_factory=lambda: _int("HISTORY_TURNS", 6))
    # Rewrite follow-ups ("how are errors handled in that?") into standalone questions before
    # searching, so retrieval finds the code the conversation is about. Costs one short LLM call.
    rewrite_followups: bool = field(
        default_factory=lambda: os.environ.get("REWRITE_FOLLOWUPS", "true").strip().lower() not in {"0", "false", "no"}
    )

    # --- Agentic (Deep) mode ---
    agent_max_steps: int = field(default_factory=lambda: _int("AGENT_MAX_STEPS", 6))

    # --- HTTP ---
    cors_origins: list[str] = field(
        default_factory=lambda: _list("CORS_ORIGINS", ["http://localhost:5173", "http://127.0.0.1:5173"])
    )

    @property
    def provider(self) -> str:
        if self.llm_provider in PROVIDERS:
            return self.llm_provider
        if self.gemini_api_key:
            return "gemini"
        return "openai" if self.openai_api_key else "ollama"

    @property
    def embedding_provider(self) -> str:
        """Where embeddings come from: Gemini, or the local Ollama server for the other providers."""
        return "gemini" if self.provider == "gemini" else "ollama"

    @property
    def generation_model(self) -> str:
        return self.generation_model_override or DEFAULT_MODELS[self.provider]["generation"]

    @property
    def embedding_model(self) -> str:
        return self.embedding_model_override or DEFAULT_MODELS[self.provider]["embedding"]

    @property
    def embedding_id(self) -> str:
        """Identifies the vector space; repos indexed under a different one must be re-indexed."""
        suffix = f"@{self.embedding_dimensions}" if self.embedding_provider == "gemini" else ""
        return f"{self.embedding_provider}:{self.embedding_model}{suffix}"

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
