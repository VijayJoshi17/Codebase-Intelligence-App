"""Wires the services together. One instance lives on ``app.state.services``."""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings
from app.services.agent import Agent
from app.services.graph import GraphStore
from app.services.history import HistoryStore
from app.services.indexer import Indexer
from app.services.knowledge_graph import KnowledgeGraphStore
from app.services.llm import Embedder, Generator, ProviderStatus, build_provider
from app.services.query_expansion import QueryExpander
from app.services.registry import RepoRegistry
from app.services.retrieval import Retriever
from app.services.updates import Updater
from app.services.vector_store import VectorStore


@dataclass
class Services:
    settings: Settings
    registry: RepoRegistry
    store: VectorStore
    graphs: GraphStore
    knowledge: KnowledgeGraphStore
    embedder: Embedder
    generator: Generator
    retriever: Retriever
    indexer: Indexer
    agent: Agent
    histories: HistoryStore | None = None
    updater: Updater | None = None

    def llm_status(self) -> ProviderStatus:
        """Whether the configured provider can be used right now (key set / Ollama running + models pulled)."""
        status = getattr(self.embedder, "status", None)
        return status() if callable(status) else ProviderStatus(True)


def build_services(
    settings: Settings,
    embedder: Embedder | None = None,
    generator: Generator | None = None,
    clone=None,
) -> Services:
    provider = build_provider(settings)
    embedder = embedder or provider
    generator = generator or provider

    registry = RepoRegistry(settings.registry_file)
    store = VectorStore(settings.chroma_dir)
    graphs = GraphStore(settings.graph_dir)
    knowledge = KnowledgeGraphStore(settings.graph_dir)
    retriever = Retriever(settings, store, graphs, embedder, knowledge, expander=QueryExpander(generator))
    histories = HistoryStore(settings.graph_dir)
    indexer_kwargs = {"clone": clone} if clone else {}
    indexer = Indexer(
        settings,
        registry,
        store,
        graphs,
        embedder,
        generator=generator,
        knowledge=knowledge,
        on_indexed=retriever.invalidate,
        histories=histories,
        **indexer_kwargs,
    )
    agent = Agent(settings, retriever, store, generator)
    updater = Updater(settings, registry, indexer)
    return Services(
        settings, registry, store, graphs, knowledge, embedder, generator, retriever, indexer, agent, histories, updater
    )
