"""Wires the services together. One instance lives on ``app.state.services``."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.services.graph import GraphStore
from app.services.indexer import Indexer
from app.services.llm import Embedder, GeminiProvider, Generator
from app.services.registry import RepoRegistry
from app.services.retrieval import Retriever
from app.services.vector_store import VectorStore


@dataclass
class Services:
    settings: Settings
    registry: RepoRegistry
    store: VectorStore
    graphs: GraphStore
    embedder: Embedder
    generator: Generator
    retriever: Retriever
    indexer: Indexer

    @property
    def llm_configured(self) -> bool:
        return bool(self.settings.gemini_api_key) or not isinstance(self.embedder, GeminiProvider)


def build_services(
    settings: Settings,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
    clone=None,
) -> Services:
    provider = GeminiProvider(settings)
    embedder = embedder or provider
    generator = generator or provider

    registry = RepoRegistry(settings.registry_file)
    store = VectorStore(settings.chroma_dir)
    graphs = GraphStore(settings.graph_dir)
    retriever = Retriever(settings, store, graphs, embedder)
    indexer_kwargs = {"clone": clone} if clone else {}
    indexer = Indexer(settings, registry, store, graphs, embedder, on_indexed=retriever.invalidate, **indexer_kwargs)
    return Services(settings, registry, store, graphs, embedder, generator, retriever, indexer)
