"""GraphRAG retrieval over code.

1. **Hybrid search** finds seed chunks: vector similarity plus BM25 over identifiers, fused with
   reciprocal-rank fusion.
2. **Local graph search** links entities, meaning symbols named in the question and symbols
   inside the top hits, to the knowledge graph, then adds the code of their callers and callees.
3. **Global graph search** picks the community (module) summaries most relevant to the
   question, plus more of them for broad "how is this organised" questions.
4. Remaining budget goes to files connected by imports.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import Counter
from dataclasses import dataclass, field

from app.core.config import Settings
from app.services.graph import GraphStore, related_files
from app.services.keyword_search import BM25Index
from app.services.knowledge_graph import Community, KnowledgeGraph, KnowledgeGraphStore, Symbol, cosine
from app.services.llm import Embedder
from app.services.paths import is_secondary_path, is_type_path, path_weight  # noqa: F401 - re-exported
from app.services.query_expansion import QueryExpander
from app.services.repo_map import central_files, ensure_ranked, key_symbol, render_repo_map
from app.services.reranker import get_reranker, rerank_text, weight_bonus
from app.services.vector_store import StoredChunk, VectorStore

log = logging.getLogger(__name__)

RRF_K = 60

_BROAD_RE = re.compile(
    r"\b(overview|architecture|structure[sd]?|organi[sz]ed|organi[sz]ation|high[- ]level|big picture|"
    r"main (parts|components|modules|pieces)|what does (this|the) (project|repo|repository|library|app|codebase) do|"
    r"how does (this|the) (project|repo|repository|codebase) work|walk me through|where (do|should) i start)\b",
    re.I,
)
_IDENT_RE = re.compile(r"[A-Za-z_][\w.]*[\w]")


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: StoredChunk
    match: str  # semantic | keyword | hybrid | graph | related | agent
    similarity: float | None  # cosine similarity when known
    note: str | None = None  # why a graph chunk was added, e.g. "called by Signer.sign"


@dataclass
class Retrieval:
    chunks: list[RetrievedChunk] = field(default_factory=list)
    communities: list[Community] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)  # "a calls b" lines between retrieved symbols
    repo_map: str | None = None  # outline of the most central files, for broad questions
    expansion: str | None = None  # code terms searched along with the question (EXPAND_QUERIES)
    history: list[str] = field(default_factory=list)  # git history of the retrieved code, for why/when questions


def is_broad_question(question: str) -> bool:
    return bool(_BROAD_RE.search(question))


def linked_symbols(question: str, kg: KnowledgeGraph) -> list[Symbol]:
    """Symbols the question names explicitly, e.g. ``Signer.sign`` or ``get_signature``."""
    found: dict[str, Symbol] = {}
    for token in _IDENT_RE.findall(question):
        candidates = [token]
        if "." in token:
            candidates.append(token.rsplit(".", 1)[-1])
        for candidate in candidates:
            looks_like_code = (
                "_" in candidate or "." in candidate or any(ch.isupper() for ch in candidate[1:]) or len(candidate) >= 6
            )
            if len(candidate) < 3 or not looks_like_code:
                continue
            matches = kg.find(candidate)
            if 0 < len(matches) <= 3:  # ignore names defined everywhere
                for sym in matches:
                    found.setdefault(sym.id, sym)
                break
    return list(found.values())


# A match on a definition's name is stronger evidence than one in its body or comments
# ("default retry settings" -> `defaultRetryOptions`), so the name counts this many times.
SYMBOL_BOOST = 3


def _keyword_text(chunk: StoredChunk) -> str:
    """What BM25 indexes for a chunk: path, the symbol's name (boosted), context line and code."""
    code = chunk.kind in {"function", "class", "method", "constant"}  # not Markdown headings
    name = chunk.symbol.rsplit(".", 1)[-1] if chunk.symbol and code else ""
    return f"{chunk.path} {' '.join([name] * SYMBOL_BOOST)} {chunk.symbol or ''} {chunk.context or ''} {chunk.text}"


def _main_language(by_id: dict) -> str:
    languages = Counter(c.language for c in by_id.values() if c.kind not in {"section", "code"})
    return languages.most_common(1)[0][0] if languages else ""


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
        index = BM25Index([c.id for c in chunks], [_keyword_text(c) for c in chunks])
        with self._lock:
            self._entries[repo_id] = (count, index, by_id)
        return index, by_id

    def invalidate(self, repo_id: str) -> None:
        with self._lock:
            self._entries.pop(repo_id, None)


class Retriever:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        graphs: GraphStore,
        embedder: Embedder,
        knowledge: KnowledgeGraphStore | None = None,
        expander: QueryExpander | None = None,
    ):
        self.settings = settings
        self.store = store
        self.graphs = graphs
        self.embedder = embedder
        self.knowledge = knowledge
        self.expander = expander  # used when settings.expand_queries is on
        self.keyword_cache = _KeywordCache(store)

    def invalidate(self, repo_id: str) -> None:
        self.keyword_cache.invalidate(repo_id)

    # ------------------------------------------------------------------
    def retrieve(self, repo_id: str, question: str, expansion: str | None = None) -> Retrieval:
        """``expansion``: search terms already computed (e.g. with the follow-up rewrite); None lets
        the retriever expand the question itself when ``EXPAND_QUERIES`` is on, "" means none."""
        bm25, by_id = self.keyword_cache.get(repo_id)
        if expansion is None:
            expansion = self._expansion(question, by_id)
        search_text = f"{question}\n{expansion}" if expansion else question
        query_embedding = self.embedder.embed_query(search_text)
        hits = self._hybrid(repo_id, question, query_embedding, bm25, by_id, search_text=search_text)
        kg = self.knowledge.load(repo_id) if self.knowledge else None

        result = Retrieval(chunks=list(hits), expansion=expansion or None)
        if kg:
            result.chunks.extend(self._local_graph(question, kg, hits, by_id))
            if is_broad_question(question):
                self._add_repo_map(repo_id, kg, by_id, result)
            result.communities = self._global_graph(question, kg, query_embedding, result.chunks)
            result.relations = self.relations(kg, result.chunks)
        result.chunks.extend(self._related(repo_id, query_embedding, result.chunks))
        return result

    def search(self, repo_id: str, query: str, limit: int) -> list[RetrievedChunk]:
        """Hybrid search only (no graph expansion); used by the agent's search tool."""
        bm25, by_id = self.keyword_cache.get(repo_id)
        return self._hybrid(repo_id, query, self.embedder.embed_query(query), bm25, by_id, limit)

    def chunks_by_id(self, repo_id: str) -> dict[str, StoredChunk]:
        return self.keyword_cache.get(repo_id)[1]

    # -- 1. hybrid search ------------------------------------------------
    def _expansion(self, question: str, by_id: dict) -> str:
        """Likely code terms for the question (``EXPAND_QUERIES``), or "" when off or failed."""
        if not (self.settings.expand_queries and self.expander):
            return ""
        return self.expander.expand(question, _main_language(by_id))

    def language_hint(self, repo_id: str) -> str:
        """The repository's main programming language, to steer naming guesses."""
        return _main_language(self.keyword_cache.get(repo_id)[1])

    def _hybrid(
        self, repo_id, question, query_embedding, bm25, by_id, limit: int | None = None, search_text: str | None = None
    ) -> list[RetrievedChunk]:
        """``search_text`` is what keyword search looks for (the question plus any expansion); the
        question alone decides down-weighting, so an expansion term like "test" can't change it."""
        pool = self.settings.candidate_pool
        semantic = self.store.query(repo_id, query_embedding, pool)
        keyword = bm25.search(search_text or question, pool)

        fused: dict[str, float] = {}
        for rank, (chunk, _sim) in enumerate(semantic):
            fused[chunk.id] = fused.get(chunk.id, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, (chunk_id, _score) in enumerate(keyword):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        similarity = {chunk.id: sim for chunk, sim in semantic}
        keyword_ids = {chunk_id for chunk_id, _ in keyword}
        chunks_by_id = {**by_id, **{chunk.id: chunk for chunk, _ in semantic}}

        secondary, types = self.settings.secondary_file_weight, self.settings.type_file_weight
        weights: dict[str, float] = {}
        if secondary != 1.0 or types != 1.0:
            for chunk_id in fused:
                chunk = chunks_by_id.get(chunk_id)
                if chunk:
                    weights[chunk_id] = path_weight(chunk.path, question, secondary, types)
                    fused[chunk_id] *= weights[chunk_id]

        ranked = sorted(fused, key=fused.get, reverse=True)
        ranked = self._rerank(question, ranked, chunks_by_id, weights)

        results = []
        for chunk_id in ranked[: limit or self.settings.top_k]:
            if chunk_id not in chunks_by_id:
                continue
            in_sem, in_kw = chunk_id in similarity, chunk_id in keyword_ids
            match = "hybrid" if in_sem and in_kw else ("semantic" if in_sem else "keyword")
            results.append(RetrievedChunk(chunks_by_id[chunk_id], match, similarity.get(chunk_id)))
        return results

    def _rerank(self, question: str, ranked: list[str], chunks_by_id: dict, weights: dict[str, float]) -> list[str]:
        """Re-order the top fused candidates with a cross-encoder (when ``RERANKER`` is set)."""
        reranker = get_reranker(self.settings.reranker)
        if reranker is None:
            return ranked
        pool = [cid for cid in ranked[: self.settings.rerank_pool] if cid in chunks_by_id]
        docs = [
            rerank_text(chunks_by_id[cid].header(), getattr(chunks_by_id[cid], "context", None), chunks_by_id[cid].text)
            for cid in pool
        ]
        try:
            scores = reranker.score(question, docs)
        except Exception as exc:  # noqa: BLE001 - a reranker problem must not break search
            log.warning("Reranking failed (%s); using hybrid order", exc)
            return ranked
        # Keep the down-weighting of tests, docs and type files as a logit offset.
        adjusted = {cid: s + weight_bonus(weights.get(cid, 1.0)) for cid, s in zip(pool, scores, strict=True)}
        return sorted(pool, key=adjusted.get, reverse=True) + ranked[len(pool) :]

    # -- repo map (broad questions) ---------------------------------------
    def _add_repo_map(self, repo_id: str, kg: KnowledgeGraph, by_id: dict, result: Retrieval) -> None:
        """Broad questions: put the most central files' key code near the top, and attach the map.

        Similarity search answers "how is this organised?" poorly (no code looks like that
        question), so the files the repo map ranks most central are added after the top hits.
        """
        limit = self.settings.repo_map_chunks
        ensure_ranked(kg, self.graphs.load(repo_id))
        if self.settings.repo_map_files > 0:
            result.repo_map = render_repo_map(kg, max_files=self.settings.repo_map_files) or None
        if limit <= 0:
            return
        have_files = {r.chunk.path for r in result.chunks}
        chunks_of: dict[str, list[StoredChunk]] = {}
        for chunk in by_id.values():
            chunks_of.setdefault(chunk.path, []).append(chunk)
        central: list[RetrievedChunk] = []
        for path in central_files(kg, limit * 2):
            if path in have_files or path not in chunks_of:
                continue
            sym = key_symbol(kg, path)
            chunk = by_id.get(sym.chunk_id or "") if sym else None
            chunk = chunk or min(chunks_of[path], key=lambda c: c.start_line)
            central.append(RetrievedChunk(chunk, "graph", None, f"{path} is one of the most central files"))
            if len(central) >= limit:
                break
        result.chunks[3:3] = central  # right after the best search hits

    # -- 2. local graph search -------------------------------------------
    def _local_graph(self, question, kg, hits, by_id) -> list[RetrievedChunk]:
        limit = self.settings.max_graph_chunks
        if limit <= 0:
            return []
        have = {r.chunk.id for r in hits}
        added: list[RetrievedChunk] = []

        def add(sym: Symbol, note: str) -> bool:
            chunk = by_id.get(sym.chunk_id or "")
            if not chunk or chunk.id in have:
                return False
            have.add(chunk.id)
            added.append(RetrievedChunk(chunk, "graph", None, note))
            return len(added) >= limit

        # Entities named in the question come first: their own code, then their neighbours.
        named = linked_symbols(question, kg)
        for sym in named:
            if add(sym, f"{sym.qualname} is named in the question"):
                return added
        if is_broad_question(question):
            return added  # broad questions are answered from module summaries (global search)

        seeds = list(named)
        for hit in hits[:4]:
            seeds.extend(kg.symbols_in(hit.chunk.path, hit.chunk.start_line, hit.chunk.end_line))

        seen_neighbours: set[str] = set()
        neighbours: list[tuple[int, Symbol, str]] = []
        unique_seeds = list({s.id: s for s in seeds}.values())
        for rank, seed in enumerate(unique_seeds):
            for callee in kg.callees(seed.id):
                if callee not in seen_neighbours:
                    seen_neighbours.add(callee)
                    target = kg.symbols[callee]
                    verb = "used by" if target.kind == "constant" else "called by"
                    neighbours.append((rank, target, f"{verb} {seed.qualname}"))
            for caller in kg.callers(seed.id):
                if caller not in seen_neighbours:
                    seen_neighbours.add(caller)
                    verb = "uses" if seed.kind == "constant" else "calls"
                    neighbours.append((rank, kg.symbols[caller], f"{verb} {seed.qualname}"))
        for _rank, sym, note in sorted(neighbours, key=lambda item: item[0]):
            if add(sym, note):
                break
        return added

    # -- 3. global graph search ------------------------------------------
    def _global_graph(self, question, kg, query_embedding, chunks) -> list[Community]:
        if not kg.communities:
            return []
        broad = is_broad_question(question)
        k = self.settings.community_top_k_broad if broad else self.settings.community_top_k
        if k <= 0:
            return []
        hit_counts: dict[int, int] = {}
        for item in chunks:
            cid = kg.file_community.get(item.chunk.path)
            if cid is not None:
                hit_counts[cid] = hit_counts.get(cid, 0) + 1

        def score(c: Community) -> float:
            semantic = cosine(query_embedding, c.embedding) if c.embedding else 0.0
            return semantic + 0.05 * min(hit_counts.get(c.id, 0), 4) + (0.02 * min(len(c.files), 10) if broad else 0.0)

        return sorted(kg.communities, key=score, reverse=True)[:k]

    def relations(self, kg: KnowledgeGraph, chunks: list[RetrievedChunk], limit: int = 30) -> list[str]:
        present: dict[str, Symbol] = {}
        for item in chunks:
            for sym in kg.symbols_in(item.chunk.path, item.chunk.start_line, item.chunk.end_line):
                present[sym.id] = sym
        lines = []
        for sym_id, sym in present.items():
            targets = [kg.symbols[c] for c in kg.callees(sym_id)]
            sources = [kg.symbols[c] for c in kg.callers(sym_id)]
            # Edges to constants are "uses", not calls.
            callees = [t for t in targets if t.kind != "constant"][:6]
            used = [t for t in targets if t.kind == "constant"][:6]
            if callees:
                lines.append(f"{sym.qualname} ({sym.path}) calls: {', '.join(c.qualname for c in callees)}")
            if used:
                lines.append(f"{sym.qualname} ({sym.path}) uses: {', '.join(c.qualname for c in used)}")
            if sources and sym.kind == "constant":
                lines.append(f"{sym.qualname} ({sym.path}) is used by: {', '.join(c.qualname for c in sources[:6])}")
            elif sources:
                lines.append(f"{sym.qualname} ({sym.path}) is called by: {', '.join(c.qualname for c in sources[:6])}")
        return lines[:limit]

    # -- 4. import neighbours --------------------------------------------
    def _related(self, repo_id: str, embedding: list[float], hits: list[RetrievedChunk]) -> list[RetrievedChunk]:
        limit = self.settings.max_related_chunks
        if limit <= 0 or not hits:
            return []
        hit_paths = list(dict.fromkeys(r.chunk.path for r in hits))
        related = related_files(hit_paths, self.graphs.load(repo_id), depth=1)[:50]
        if not related:
            return []
        have = {r.chunk.id for r in hits}
        extra: list[RetrievedChunk] = []
        seen_paths: set[str] = set()
        for chunk, sim in self.store.query(repo_id, embedding, limit * 4, paths=related):
            if chunk.path in seen_paths or chunk.id in have:
                continue
            seen_paths.add(chunk.path)
            extra.append(RetrievedChunk(chunk, "related", sim, "imported by or imports a matching file"))
            if len(extra) >= limit:
                break
        return extra
