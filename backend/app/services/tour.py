"""Guided tour: an onboarding view of a repository, built from the index.

* **Read these first**: the most central source files (repo map ranking), entry points first,
  each with why it matters and its most important classes and functions.
* **How it fits together**: the modules GraphRAG found and which depend on which, from imports
  and cross-module calls, arranged in layers from the code that drives the project down to the
  foundations everything else uses.
* **Modules**: each module's summary, key symbols, what it uses and what uses it, and its tests.

All of it is derived from the knowledge graph without a model. ``guide_prompt`` builds the
prompt for an optional written guide, which is saved per commit so it is generated once.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from app.services.graph import Graph
from app.services.impact import is_test_path
from app.services.knowledge_graph import Community, KnowledgeGraph, Symbol
from app.services.paths import is_secondary_path, is_type_path
from app.services.repo_map import central_files, ensure_ranked, render_repo_map
from app.services.vector_store import VectorStore

MAX_STOPS = 8
SYMBOLS_PER_STOP = 4
SYMBOLS_PER_MODULE = 6


@dataclass
class Stop:
    path: str
    reason: str
    module: int | None
    entry: bool
    imported_by: int
    imports: int
    symbols: list[Symbol]


@dataclass
class ModuleCard:
    community: Community
    key_symbols: list[Symbol]
    depends_on: list[tuple[int, float]]  # (module id, weight), strongest first
    used_by: list[tuple[int, float]]
    layer: int  # 0 = foundation (uses no other module); higher = builds on more layers
    secondary: bool  # tests, docs or examples only
    tests: list[str]
    lines: int


@dataclass
class Tour:
    stops: list[Stop]
    modules: list[ModuleCard]
    edges: list[tuple[int, int, float]]  # (from module, to module it depends on, weight)
    languages: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        def sym(s: Symbol) -> dict:
            return {
                "qualname": s.qualname,
                "kind": s.kind,
                "path": s.path,
                "start": s.start_line,
                "end": s.end_line,
                "signature": " ".join(s.signature.split())[:200],
            }

        return {
            "stops": [
                {
                    "path": s.path,
                    "reason": s.reason,
                    "module": s.module,
                    "entry": s.entry,
                    "imported_by": s.imported_by,
                    "imports": s.imports,
                    "symbols": [sym(x) for x in s.symbols],
                }
                for s in self.stops
            ],
            "modules": [
                {
                    "id": m.community.id,
                    "title": m.community.title,
                    "summary": m.community.summary,
                    "generated": m.community.generated,
                    "files": m.community.files,
                    "key_symbols": [sym(x) for x in m.key_symbols],
                    "depends_on": [{"id": i, "weight": round(w, 2)} for i, w in m.depends_on],
                    "used_by": [{"id": i, "weight": round(w, 2)} for i, w in m.used_by],
                    "layer": m.layer,
                    "secondary": m.secondary,
                    "tests": m.tests,
                    "lines": m.lines,
                }
                for m in self.modules
            ],
            "edges": [{"source": a, "target": b, "weight": round(w, 2)} for a, b, w in self.edges],
        }


def _module_edges(kg: KnowledgeGraph, graph: Graph) -> dict[tuple[int, int], float]:
    """Module A depends on module B: A's files import B's files, or A's code calls B's code."""
    edges: dict[tuple[int, int], float] = defaultdict(float)
    for path, edge in graph.items():
        a = kg.file_community.get(path)
        for target in edge.get("imports", []):
            b = kg.file_community.get(target)
            if a is not None and b is not None and a != b:
                edges[(a, b)] += 1.0
    for caller_id, callee_id in kg.calls:
        caller, callee = kg.symbols.get(caller_id), kg.symbols.get(callee_id)
        if not caller or not callee:
            continue
        a, b = kg.file_community.get(caller.path), kg.file_community.get(callee.path)
        if a is not None and b is not None and a != b:
            edges[(a, b)] += 0.25
    return edges


def _layers(ids: list[int], edges: dict[tuple[int, int], float]) -> dict[int, int]:
    """Layer each module so that, as far as possible, a module sits above the modules it uses.

    Module graphs are full of cycles, so this is the first two steps of a Sugiyama layout: the
    greedy heuristic of Eades, Lin and Smyth orders the modules to keep the heaviest dependencies
    pointing one way, the few edges that point back are set aside, and each module's layer is the
    longest chain of remaining dependencies below it (0 = a foundation that uses nothing else).
    """
    nodes = set(ids)
    out_w: dict[int, dict[int, float]] = defaultdict(dict)
    in_w: dict[int, dict[int, float]] = defaultdict(dict)
    for (a, b), w in edges.items():
        if a in nodes and b in nodes and a != b:
            out_w[a][b] = w
            in_w[b][a] = w
    remaining = set(nodes)
    head: list[int] = []  # users of other modules
    tail: list[int] = []  # foundations, filled from the end
    while remaining:
        changed = True
        while changed:
            changed = False
            for n in sorted(remaining):
                if not any(m in remaining for m in out_w[n]):  # uses nothing left: a sink
                    tail.append(n)
                    remaining.discard(n)
                    changed = True
            for n in sorted(remaining):
                if not any(m in remaining for m in in_w[n]):  # used by nothing left: a source
                    head.append(n)
                    remaining.discard(n)
                    changed = True
        if remaining:

            def flow(n: int) -> float:
                return sum(w for m, w in out_w[n].items() if m in remaining) - sum(
                    w for m, w in in_w[n].items() if m in remaining
                )

            best = max(sorted(remaining), key=flow)
            head.append(best)
            remaining.discard(best)
    order = {n: i for i, n in enumerate([*head, *reversed(tail)])}

    layer: dict[int, int] = {}
    for n in sorted(nodes, key=lambda n: -order[n]):  # dependencies (later in the order) first
        below = [layer[m] for m in out_w[n] if order[m] > order[n] and m in layer]
        layer[n] = 1 + max(below) if below else 0
    return layer


_TYPE_VAR_RE = re.compile(r"^[A-Z]$|^T_\w+$|^[A-Z]\w*_co$|^[A-Z]\w*_contra$")


def _key_symbols(symbols: list[Symbol], limit: int) -> list[Symbol]:
    """The most important symbols a reader should know: public classes, functions and constants.
    Private helpers and type variables only appear when a file has nothing else."""

    def readable(sym: Symbol) -> bool:
        if sym.name.startswith("_"):
            return False
        return sym.kind in ("class", "function") or (sym.kind == "constant" and not _TYPE_VAR_RE.match(sym.name))

    top_level = [x for x in symbols if x.kind != "method"]
    chosen = [x for x in top_level if readable(x)] or top_level
    return sorted(chosen, key=lambda x: -x.rank)[:limit]


_ENTRY_STEMS = {"__main__", "main", "cli", "server", "app", "index", "manage", "wsgi", "asgi"}
MAX_ENTRIES = 2


def _is_entry(path: str, graph: Graph) -> bool:
    """Where execution starts: main/cli/server/app files that use other files (package
    ``__init__`` re-export files are not entry points for a reader)."""
    stem = posixpath.splitext(posixpath.basename(path))[0].lower()
    return stem in _ENTRY_STEMS and bool(graph.get(path, {}).get("imports"))


def _reason(path: str, entry: bool, imported_by: int, imports: int, community: Community | None) -> str:
    parts = []
    if entry:
        parts.append("entry point")
    if imported_by:
        parts.append(f"imported by {imported_by} file{'s' if imported_by != 1 else ''}")
    if imports:
        parts.append(f"uses {imports} other file{'s' if imports != 1 else ''}")
    if community:
        parts.append(f"core of {community.title}")
    text = ", ".join(parts) or "central to the code graph"
    return text[0].upper() + text[1:]


def build_tour(kg: KnowledgeGraph | None, graph: Graph, max_stops: int = MAX_STOPS) -> Tour:
    kg = kg or KnowledgeGraph()
    ensure_ranked(kg, graph)

    # Reading order: the most central source files; entry points lead, then by rank.
    candidates = central_files(kg, max_stops * 2) or sorted(
        (p for p in graph if not is_secondary_path(p) and not is_type_path(p)),
        key=lambda p: -len(graph[p].get("imported_by", [])),
    )
    by_rank = sorted(candidates, key=lambda p: -kg.file_rank.get(p, 0.0))
    entries = [p for p in by_rank if _is_entry(p, graph)][:MAX_ENTRIES]
    ordered = [*entries, *(p for p in by_rank if p not in entries)][:max_stops]
    stops = []
    for path in ordered:
        edge = graph.get(path, {"imports": [], "imported_by": []})
        symbols = _key_symbols(kg.symbols_of(path), SYMBOLS_PER_STOP)
        stops.append(
            Stop(
                path=path,
                reason=_reason(
                    path,
                    path in entries,
                    len(edge.get("imported_by", [])),
                    len(edge.get("imports", [])),
                    kg.community_of(path),
                ),
                module=kg.file_community.get(path),
                entry=path in entries,
                imported_by=len(edge.get("imported_by", [])),
                imports=len(edge.get("imports", [])),
                symbols=sorted(symbols, key=lambda s: s.start_line),
            )
        )

    edges = _module_edges(kg, graph)
    code: dict[int, list[Symbol]] = {}
    for c in kg.communities:
        files = set(c.files)
        code[c.id] = [s for s in kg.symbols.values() if s.path in files and s.kind != "method"]
    # Tests, docs, examples and config-only modules are listed but kept out of the map.
    secondary = {
        c.id for c in kg.communities if not code[c.id] or (c.files and all(is_secondary_path(p) for p in c.files))
    }
    layers = _layers([c.id for c in kg.communities if c.id not in secondary], edges)
    modules = []
    for c in kg.communities:
        symbols = code[c.id]
        modules.append(
            ModuleCard(
                community=c,
                key_symbols=_key_symbols(symbols, SYMBOLS_PER_MODULE),
                depends_on=sorted(((b, w) for (a, b), w in edges.items() if a == c.id), key=lambda x: -x[1]),
                used_by=sorted(((a, w) for (a, b), w in edges.items() if b == c.id), key=lambda x: -x[1]),
                layer=layers.get(c.id, 0),
                secondary=c.id in secondary,
                tests=sorted(p for p in c.files if is_test_path(p)),
                lines=sum(s.end_line - s.start_line + 1 for s in symbols),
            )
        )
    # Source modules first, the most depended-on code before what builds on it.
    modules.sort(key=lambda m: (m.secondary, m.layer, -len(m.used_by), m.community.id))
    return Tour(stops=stops, modules=modules, edges=[(a, b, w) for (a, b), w in edges.items()])


# ---------------------------------------------------------------------------
# Text rendering and the written guide
# ---------------------------------------------------------------------------


def render_tour(tour: Tour) -> str:
    titles = {m.community.id: m.community.title for m in tour.modules}
    out = ["Read these first:"]
    for n, stop in enumerate(tour.stops, 1):
        out.append(f"{n}. {stop.path} — {stop.reason}")
        for s in stop.symbols:
            out.append(f"     {s.qualname} ({s.kind}) {s.path}:{s.start_line}-{s.end_line}")
    out.append("\nModules (and what they depend on):")
    for m in tour.modules:
        deps = ", ".join(titles.get(i, str(i)) for i, _ in m.depends_on[:5]) or "nothing else"
        tag = " [tests/docs]" if m.secondary else ""
        out.append(f"- {m.community.title}{tag} ({len(m.community.files)} files): {m.community.summary}")
        out.append(f"  depends on: {deps}")
        if m.key_symbols:
            out.append(
                "  key code: "
                + ", ".join(f"{s.qualname} ({s.path}:{s.start_line}-{s.end_line})" for s in m.key_symbols[:4])
            )
    return "\n".join(out)


GUIDE_SYSTEM = """You write onboarding guides for developers who are new to a codebase. You are given the project's README, its most central files with their key classes and functions, and the modules found in its code graph with what each depends on.

Write a concise guide in Markdown with these sections:
## What this project is
## How the code is organised
## How it works
## Read the code in this order
## Where to make common changes

In "How it works", follow the main path through the code (a request, a command, a call into the library) from where it starts to where the work happens, naming the functions involved. Cite code as `path/to/file.ext:START-END` using the line numbers given. Only state what the material shows; don't invent features. Keep it under 700 words."""


def _readme(store: VectorStore, repo_id: str, graph: Graph, max_chars: int = 3000) -> str:
    readmes = sorted(
        (p for p in graph if posixpath.basename(p).lower().startswith("readme")),
        key=lambda p: (p.count("/"), len(p)),
    )
    if not readmes:
        return ""
    chunks = store.all_chunks(repo_id, path=readmes[0])
    text = "\n".join(c.text for c in sorted(chunks, key=lambda c: c.start_line))
    return text[:max_chars]


def guide_prompt(
    store: VectorStore, repo_id: str, repo_name: str, tour: Tour, kg: KnowledgeGraph | None, graph: Graph
) -> str:
    parts = [f'Repository: "{repo_name}"']
    readme = _readme(store, repo_id, graph)
    if readme:
        parts += ["", "## README (excerpt)", readme]
    parts += ["", "## Tour", render_tour(tour)]
    if kg:
        repo_map = render_repo_map(kg)
        if repo_map:
            parts += ["", "## Repo map (signatures of the central files)", repo_map]
    parts.append("\nWrite the onboarding guide.")
    return "\n".join(parts)


class GuideCache:
    """The written guide for each repository, kept for the commit it was written from."""

    def __init__(self, directory: Path):
        self.directory = directory

    def _file(self, repo_id: str) -> Path:
        return self.directory / f"{repo_id}.guide.json"

    def get(self, repo_id: str, commit: str | None) -> str | None:
        try:
            data = json.loads(self._file(repo_id).read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return data.get("text") if data.get("commit") == commit else None

    def put(self, repo_id: str, commit: str | None, text: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._file(repo_id).write_text(json.dumps({"commit": commit, "text": text}))

    def delete(self, repo_id: str) -> None:
        self._file(repo_id).unlink(missing_ok=True)
