"""Repo map: the repository's most central files and symbols, ranked with PageRank.

The idea comes from aider's repo map: build a graph of what refers to what, rank it with
PageRank, and show the top of it as a compact outline (files with their key classes and
functions as signatures). Here the graph is the one the index already has:

* **Files** are ranked over imports plus cross-file calls, in both directions. Ranking along the
  edges rewards files many others depend on (``utils/merge.ts``); ranking against them rewards
  entry points that tie the project together (``index.ts``). Tests, docs, examples and type
  files are down-weighted.
* **Symbols** are ranked over the call graph (being called by important code makes you
  important), then scaled by their file's rank.

The map helps broad questions ("how is this organised?"), which similarity search answers
poorly: retrieval adds the central files' code, the answer prompt gets the map, and Deep mode has
a ``repo_map`` tool. Ranking needs no LLM calls and takes milliseconds.
"""

from __future__ import annotations

import math
import posixpath
from collections import defaultdict

from app.services.graph import Graph
from app.services.knowledge_graph import KnowledgeGraph, Symbol
from app.services.paths import is_secondary_path, is_type_path

DAMPING = 0.85
SECONDARY_WEIGHT = 0.2  # tests, docs, examples
TYPE_WEIGHT = 0.5  # type-definition files
ENTRY_BOOST = 1.5  # index.ts, main.go, __init__.py...
HUB_FLOOR = 0.1  # so a file that uses nothing still ranks by how much it is used


def pagerank(
    nodes: list[str], edges: dict[str, dict[str, float]], damping: float = DAMPING, iterations: int = 60
) -> dict[str, float]:
    """PageRank by power iteration over weighted edges ``edges[src][dst] = weight``.

    Rank from nodes without outgoing edges is spread evenly, as in the standard formulation.
    """
    n = len(nodes)
    if n == 0:
        return {}
    rank = dict.fromkeys(nodes, 1.0 / n)
    out_weight = {node: sum(edges.get(node, {}).values()) for node in nodes}
    for _ in range(iterations):
        dangling = sum(rank[node] for node in nodes if out_weight[node] == 0)
        nxt = dict.fromkeys(nodes, (1.0 - damping) / n + damping * dangling / n)
        for src in nodes:
            total = out_weight[src]
            if total == 0:
                continue
            share = damping * rank[src] / total
            for dst, weight in edges.get(src, {}).items():
                if dst in nxt:
                    nxt[dst] += share * weight
        delta = sum(abs(nxt[node] - rank[node]) for node in nodes)
        rank = nxt
        if delta < 1e-9:
            break
    return rank


_ENTRY_NAMES = {"index", "main", "__init__", "__main__", "app", "lib", "mod", "server", "cli"}


def _is_entry_point(path: str) -> bool:
    """Conventional entry files: index.ts, main.go, __init__.py, lib.rs, app.py..."""
    stem = posixpath.basename(path).split(".", 1)[0].lower()
    return stem in _ENTRY_NAMES


def _path_factor(path: str) -> float:
    if is_secondary_path(path):
        return SECONDARY_WEIGHT
    if is_type_path(path):
        return TYPE_WEIGHT
    return 1.0


def rank_repository(kg: KnowledgeGraph, file_graph: Graph) -> None:
    """Fill ``kg.file_rank`` and every ``Symbol.rank`` (both normalised so the top is 1.0)."""
    code_files = {s.path for s in kg.symbols.values()}
    file_edges: dict[str, dict[str, float]] = defaultdict(dict)
    for path, edge in file_graph.items():
        for target in edge.get("imports", []):
            file_edges[path][target] = file_edges[path].get(target, 0.0) + 1.0
            code_files.update((path, target))
    for caller_id, callee_id in kg.calls:
        caller, callee = kg.symbols.get(caller_id), kg.symbols.get(callee_id)
        if caller and callee and caller.path != callee.path:
            # Several calls between two files count, but less than linearly.
            current = file_edges[caller.path].get(callee.path, 0.0)
            file_edges[caller.path][callee.path] = current + (0.5 if current < 3 else 0.1)

    nodes = sorted(code_files)
    depended_on = pagerank(nodes, file_edges)  # many files import or call it
    # How many other parts it uses. A plain (log-scaled) count: on small graphs a reverse PageRank
    # is flattened by teleportation and barely separates files.
    uses = {p: len(file_edges.get(p, {})) for p in nodes}
    most_used = math.log1p(max(uses.values(), default=0)) or 1.0
    hub = {p: math.log1p(uses[p]) / most_used for p in nodes}
    # Connectivity alone favours tiny leaf modules everything imports (exceptions, type guards),
    # which say little about how a project is organised, so scale by how much code a file defines.
    defined: dict[str, int] = defaultdict(int)
    for sym in kg.symbols.values():
        if sym.kind != "method":
            defined[sym.path] += sym.end_line - sym.start_line + 1
    biggest = math.log1p(max(defined.values(), default=1))
    # Core files both use and are used. The geometric mean of the two demotes pure sinks that
    # everything imports (exceptions, type guards); entry points, which use everything but nothing
    # imports, get ENTRY_BOOST instead.
    dep_top = max(depended_on.values(), default=0.0) or 1.0
    raw = {
        p: math.sqrt((depended_on[p] / dep_top) * (hub[p] + HUB_FLOOR))
        * (0.3 + math.log1p(defined.get(p, 0)) / biggest)
        * _path_factor(p)
        * (ENTRY_BOOST if _is_entry_point(p) else 1.0)
        for p in nodes
    }
    top = max(raw.values(), default=0.0) or 1.0
    kg.file_rank = {p: round(v / top, 4) for p, v in raw.items()}

    # Symbols: PageRank over calls (caller -> callee), a class also gets credit for its methods.
    symbol_edges: dict[str, dict[str, float]] = defaultdict(dict)
    for caller_id, callee_id in kg.calls:
        if caller_id != callee_id:
            symbol_edges[caller_id][callee_id] = 1.0
    ids = list(kg.symbols)
    called = pagerank(ids, symbol_edges)
    owners: dict[str, list[str]] = defaultdict(list)
    for sym in kg.symbols.values():
        if sym.kind == "method" and "." in sym.qualname:
            owners[f"{sym.path}::{sym.qualname.rsplit('.', 1)[0]}"].append(sym.id)
    scores = {}
    for sym in kg.symbols.values():
        own = called.get(sym.id, 0.0) + sum(called.get(m, 0.0) for m in owners.get(sym.id, [])) * 0.5
        scores[sym.id] = own * (0.25 + kg.file_rank.get(sym.path, 0.0))
    top = max(scores.values(), default=0.0) or 1.0
    for sym in kg.symbols.values():
        sym.rank = round(scores[sym.id] / top, 4)


def central_files(kg: KnowledgeGraph, limit: int) -> list[str]:
    """The ``limit`` most central source files (tests, docs and type files excluded)."""
    ranked = sorted(kg.file_rank.items(), key=lambda item: item[1], reverse=True)
    return [p for p, _ in ranked if not is_secondary_path(p) and not is_type_path(p)][:limit]


def key_symbol(kg: KnowledgeGraph, path: str) -> Symbol | None:
    """The highest-ranked top-level symbol of a file (its class rather than one of its methods)."""
    symbols = [s for s in kg.symbols_of(path) if s.kind != "method"] or kg.symbols_of(path)
    return max(symbols, key=lambda s: s.rank, default=None)


def render_repo_map(kg: KnowledgeGraph, max_files: int = 12, per_file: int = 6, max_chars: int = 3500) -> str:
    """An outline of the most central files with their key symbols, most important first."""
    lines: list[str] = []
    size = 0
    for path in central_files(kg, max_files):
        symbols = sorted(kg.symbols_of(path), key=lambda s: s.rank, reverse=True)
        tops = [s for s in symbols if s.kind != "method"][:per_file]
        block = [path]
        for sym in sorted(tops, key=lambda s: s.start_line):
            block.append(f"  {_label(sym)}")
            if sym.kind == "class":
                methods = [m for m in symbols if m.kind == "method" and m.qualname.startswith(sym.qualname + ".")][:4]
                block += [f"    {_label(m)}" for m in sorted(methods, key=lambda m: m.start_line)]
        text = "\n".join(block)
        if lines and size + len(text) > max_chars:
            break
        lines.append(text)
        size += len(text) + 1
    return "\n".join(lines)


def _label(sym: Symbol) -> str:
    signature = " ".join(sym.signature.split()) if sym.signature else ""
    if not signature:
        return f"{sym.kind} {sym.qualname}"
    return signature[:160]


def ensure_ranked(kg: KnowledgeGraph, file_graph: Graph) -> None:
    """Rank graphs saved before the repo map existed (re-indexing stores the ranks)."""
    if not kg.file_rank and kg.symbols:
        rank_repository(kg, file_graph)
