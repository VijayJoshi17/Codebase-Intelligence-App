"""GraphRAG for code: a knowledge graph of code entities, grouped into communities.

Entities are the functions, classes and methods defined in the repository. Relationships are
``calls`` between them, ``contains`` (a class and its methods, implied by qualified names) and
the file-level ``imports`` graph from :mod:`app.services.graph`. The graph is extracted from the
code itself (the syntax outline from :mod:`app.services.syntax`: Python's ast, tree-sitter for
other languages, declaration patterns when no grammar is available), so building it needs no
LLM calls.

Communities are found with Louvain modularity clustering over files, weighted by imports and
cross-file calls. Each community later gets a short LLM-written title and summary (see
:mod:`app.services.community_summaries`), which powers GraphRAG's "global" search for broad
questions, while the call graph powers "local" search around specific symbols.
"""

from __future__ import annotations

import json
import math
import posixpath
import re
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.services.chunking import _BOUNDARY_RE, Chunk
from app.services.graph import Graph
from app.services.paths import is_secondary_path
from app.services.scanner import SourceFile
from app.services.syntax import outline


@dataclass
class Symbol:
    id: str  # "<path>::<qualname>"
    name: str  # last part of the qualified name
    qualname: str  # e.g. "Signer.sign"
    kind: str  # function | class | method
    path: str
    start_line: int
    end_line: int
    chunk_id: str | None = None
    signature: str = ""  # e.g. "def sign(self, value: bytes) -> bytes:"
    rank: float = 0.0  # importance in the repo map (see app.services.repo_map)


@dataclass
class Community:
    id: int
    title: str
    summary: str
    files: list[str]
    key_symbols: list[str] = field(default_factory=list)
    embedding: list[float] | None = None
    generated: bool = False  # True when the title/summary came from the LLM
    fingerprint: str | None = None  # hash of its files' contents; an unchanged module keeps its summary


@dataclass
class KnowledgeGraph:
    symbols: dict[str, Symbol] = field(default_factory=dict)
    calls: list[tuple[str, str]] = field(default_factory=list)  # (caller id, callee id)
    communities: list[Community] = field(default_factory=list)
    file_community: dict[str, int] = field(default_factory=dict)
    file_rank: dict[str, float] = field(default_factory=dict)  # repo map: how central each file is

    def __post_init__(self) -> None:
        self._index()

    def _index(self) -> None:
        self._callees: dict[str, list[str]] = defaultdict(list)
        self._callers: dict[str, list[str]] = defaultdict(list)
        for src, dst in self.calls:
            self._callees[src].append(dst)
            self._callers[dst].append(src)
        self._by_name: dict[str, list[str]] = defaultdict(list)
        for sym in self.symbols.values():
            self._by_name[sym.name.lower()].append(sym.id)
            if sym.qualname != sym.name:
                self._by_name[sym.qualname.lower()].append(sym.id)
        self._by_path: dict[str, list[Symbol]] = defaultdict(list)
        for sym in self.symbols.values():
            self._by_path[sym.path].append(sym)

    # -- queries ---------------------------------------------------------------
    def callees(self, symbol_id: str) -> list[str]:
        return self._callees.get(symbol_id, [])

    def callers(self, symbol_id: str) -> list[str]:
        return self._callers.get(symbol_id, [])

    def find(self, name: str) -> list[Symbol]:
        return [self.symbols[i] for i in self._by_name.get(name.lower(), [])]

    def symbols_of(self, path: str) -> list[Symbol]:
        return sorted(self._by_path.get(path, []), key=lambda s: s.start_line)

    def symbols_in(self, path: str, start: int, end: int) -> list[Symbol]:
        """Symbols defined (at least partly) within lines ``start``-``end`` of ``path``."""
        return [s for s in self._by_path.get(path, []) if s.start_line <= end and s.end_line >= start]

    def community_of(self, path: str) -> Community | None:
        cid = self.file_community.get(path)
        return self.communities[cid] if cid is not None and cid < len(self.communities) else None

    # -- persistence -----------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "symbols": [asdict(s) for s in self.symbols.values()],
            "calls": self.calls,
            "communities": [asdict(c) for c in self.communities],
            "file_community": self.file_community,
            "file_rank": self.file_rank,
        }

    @classmethod
    def from_json(cls, data: dict) -> KnowledgeGraph:
        symbols = {s["id"]: Symbol(**s) for s in data.get("symbols", [])}
        return cls(
            symbols=symbols,
            calls=[tuple(edge) for edge in data.get("calls", [])],
            communities=[Community(**c) for c in data.get("communities", [])],
            file_community={k: int(v) for k, v in data.get("file_community", {}).items()},
            file_rank={k: float(v) for k, v in data.get("file_rank", {}).items()},
        )


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------


def _outline_symbols(file: SourceFile) -> list[tuple[Symbol, list[str], list[str]]] | None:
    """Symbols and their calls from the file's syntax outline (Python ast or tree-sitter)."""
    defs = outline(file.path, file.language, file.content)
    if defs is None:
        return None
    found: list[tuple[Symbol, list[str], list[str]]] = []
    for top in defs:
        for d in top.walk():
            symbol = Symbol(
                f"{file.path}::{d.qualname}",
                d.name,
                d.qualname,
                d.kind,
                file.path,
                d.start_line,
                d.end_line,
                signature=d.signature,
            )
            found.append((symbol, d.calls, d.uses))
    return found


_CALL_RE = re.compile(r"(?<![\w$.])(?:new\s+)?([A-Za-z_$][\w$]*)\s*\(|\.([A-Za-z_$][\w$]*)\s*\(")
_NOT_CALLS = {
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "return",
    "function",
    "typeof",
    "sizeof",
    "await",
    "yield",
    "super",
    "this",
    "self",
    "match",
    "elif",
    "else",
    "with",
    "assert",
    "fn",
    "func",
    "def",
    "class",
}
_CODE_LANGUAGES = {
    "javascript",
    "typescript",
    "java",
    "kotlin",
    "go",
    "rust",
    "c",
    "cpp",
    "csharp",
    "ruby",
    "php",
    "swift",
    "scala",
}


def _generic_symbols(file: SourceFile) -> list[tuple[Symbol, list[str], list[str]]]:
    lines = file.content.splitlines()
    starts: list[tuple[int, str, str]] = []
    for idx, line in enumerate(lines):
        match = _BOUNDARY_RE.match(line)
        if not match or not match.group("name"):
            continue
        keyword = match.group("kw")
        if keyword in {"const", "let", "var"} and not re.search(
            r"=\s*(?:async\s*)?(?:\(|function|[A-Za-z_$][\w$]*\s*=>)", line
        ):
            continue
        kind = (
            "class"
            if keyword in {"class", "interface", "struct", "trait", "impl", "enum", "object", "type"}
            else "function"
        )
        starts.append((idx, match.group("name"), kind))

    found = []
    for i, (idx, name, kind) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(lines)
        body = "\n".join(lines[idx:end])
        called = [a or b for a, b in _CALL_RE.findall(body)]
        called = [c for c in called if c != name and c not in _NOT_CALLS]
        found.append(
            (Symbol(f"{file.path}::{name}", name, name, kind, file.path, idx + 1, max(idx + 1, end)), called, [])
        )
    return found


# Names too generic to resolve without a same-file or imported definition.
_AMBIGUOUS = {
    "get",
    "set",
    "run",
    "init",
    "__init__",
    "main",
    "len",
    "str",
    "print",
    "append",
    "update",
    "items",
    "keys",
    "values",
    "format",
    "join",
    "split",
    "open",
    "read",
    "write",
    "close",
    "add",
    "remove",
    "copy",
    "map",
    "filter",
    "push",
    "then",
    "log",
    "call",
    "apply",
    "next",
    "send",
    "load",
    "save",
    "parse",
    "render",
    "start",
    "stop",
    "create",
    "delete",
    "list",
    "dict",
    "error",
    "warn",
    "info",
    "debug",
    "test",
    "setup",
    "build",
    "handle",
}


def build_knowledge_graph(files: list[SourceFile], chunks: list[Chunk], file_graph: Graph) -> KnowledgeGraph:
    extracted: list[tuple[Symbol, list[str], list[str]]] = []
    for file in files:
        from_outline = _outline_symbols(file)
        if from_outline is not None:
            extracted.extend(from_outline)
        elif file.language in _CODE_LANGUAGES:
            extracted.extend(_generic_symbols(file))  # no grammar available: declaration-keyword heuristics

    # A name defined more than once (typing.overload stubs, conditional definitions) keeps its
    # longest definition, which is the real implementation rather than a one-line stub.
    symbols: dict[str, Symbol] = {}
    for sym, _calls, _uses in extracted:
        current = symbols.get(sym.id)
        if current is None or (sym.end_line - sym.start_line) > (current.end_line - current.start_line):
            symbols[sym.id] = sym

    # Link each symbol to the smallest chunk that contains its first line.
    chunks_by_path: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_path[chunk.path].append(chunk)
    for sym in symbols.values():
        containing = [c for c in chunks_by_path.get(sym.path, []) if c.start_line <= sym.start_line <= c.end_line]
        if not containing:
            containing = [
                c
                for c in chunks_by_path.get(sym.path, [])
                if c.start_line <= sym.end_line and c.end_line >= sym.start_line
            ]
        if containing:
            sym.chunk_id = min(containing, key=lambda c: c.end_line - c.start_line).id

    by_name: dict[str, list[Symbol]] = defaultdict(list)
    for sym in symbols.values():
        by_name[sym.name].append(sym)

    def resolve(caller: Symbol, name: str) -> Symbol | None:
        candidates = [s for s in by_name.get(name, []) if s.id != caller.id]
        if not is_secondary_path(caller.path):
            # Source code never calls into tests, docs or examples.
            candidates = [s for s in candidates if not is_secondary_path(s.path)]
        if not candidates:
            return None
        same_file = [s for s in candidates if s.path == caller.path]
        if same_file:
            # Prefer a method of the caller's own class, then any definition in the file.
            owner = caller.qualname.split(".")[0] if caller.kind == "method" else None
            own = [s for s in same_file if owner and s.qualname.startswith(owner + ".")]
            return (own or same_file)[0]
        imported = set(file_graph.get(caller.path, {}).get("imports", []))
        from_imports = [s for s in candidates if s.path in imported]
        if from_imports:
            return from_imports[0]
        if name in _AMBIGUOUS or len(name) < 3:
            return None
        return candidates[0] if len(candidates) == 1 else None

    calls: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for sym, called, used in extracted:
        if sym.kind == "class":
            continue  # a class's calls are attributed to its methods
        for name in called:
            target = resolve(sym, name)
            if target and (sym.id, target.id) not in seen:
                seen.add((sym.id, target.id))
                calls.append((sym.id, target.id))
        # "Uses" edges to top-level constants (`defaultRetryOptions`, `requestMethods`), so search
        # can go from a constant to the code that uses it and back. Stored with the calls.
        for name in used:
            target = resolve(sym, name)
            if target and target.kind == "constant" and (sym.id, target.id) not in seen:
                seen.add((sym.id, target.id))
                calls.append((sym.id, target.id))

    kg = KnowledgeGraph(symbols=symbols, calls=calls)
    _detect_communities(kg, [f.path for f in files], file_graph)
    from app.services.repo_map import rank_repository  # imports this module

    rank_repository(kg, file_graph)
    return kg


# ---------------------------------------------------------------------------
# Communities
# ---------------------------------------------------------------------------

_CONTAINERS = {"src", "lib", "packages", "pkg", "internal", "cmd", "apps", "app"}
MAX_COMMUNITIES = 40


def folder_of(path: str) -> str:
    dirs = path.split("/")[:-1]
    if not dirs:
        return "/"
    return f"{dirs[0]}/{dirs[1]}" if dirs[0] in _CONTAINERS and len(dirs) > 1 else dirs[0]


def _detect_communities(kg: KnowledgeGraph, paths: list[str], file_graph: Graph) -> None:
    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    weights: Counter[tuple[str, str]] = Counter()
    for path, edges in file_graph.items():
        for target in edges.get("imports", []):
            weights[tuple(sorted((path, target)))] += 1.0
    for src, dst in kg.calls:
        a, b = kg.symbols[src].path, kg.symbols[dst].path
        if a != b:
            weights[tuple(sorted((a, b)))] += 0.5

    graph = nx.Graph()
    graph.add_nodes_from(paths)
    for (a, b), w in weights.items():
        graph.add_edge(a, b, weight=min(w, 5.0))

    connected = [n for n in graph.nodes if graph.degree(n) > 0]
    groups: list[set[str]] = []
    if connected:
        groups = [set(g) for g in louvain_communities(graph.subgraph(connected), weight="weight", seed=42)]

    # Files with no relationships (docs, config, scripts) are grouped by folder instead.
    loose: dict[str, set[str]] = defaultdict(set)
    for group in [g for g in groups if len(g) == 1] + [{n} for n in graph.nodes if graph.degree(n) == 0]:
        for path in group:
            loose[folder_of(path)].add(path)
    groups = [g for g in groups if len(g) > 1] + list(loose.values())

    groups.sort(key=lambda g: (-len(g), sorted(g)[0]))
    if len(groups) > MAX_COMMUNITIES:
        rest = set().union(*groups[MAX_COMMUNITIES - 1 :])
        groups = groups[: MAX_COMMUNITIES - 1] + [rest]

    degree = Counter()
    for src, dst in kg.calls:
        degree[src] += 1
        degree[dst] += 2  # being called matters more than calling
    communities = []
    for cid, group in enumerate(groups):
        files = sorted(group)
        members = [s for s in kg.symbols.values() if s.path in group]
        ranked = sorted(members, key=lambda s: (-degree[s.id], s.qualname))[:8]
        key = [s.qualname for s in ranked]
        title = fallback_title(files, [s.path for s in ranked])
        communities.append(Community(cid, title, fallback_summary(files, key), files, key))
        for path in files:
            kg.file_community[path] = cid
    kg.communities = communities


def fallback_title(files: list[str], central_paths: list[str] | None = None) -> str:
    """A readable name without the LLM: the folder plus its most central files.

    Source files name the module over the tests, docs and examples that cluster with them.
    """
    source = [p for p in files if not is_secondary_path(p)] or files
    folder = Counter(folder_of(p) for p in source).most_common(1)[0][0]
    central = [p for p in (central_paths or []) if p in source] or list(central_paths or [])
    stems = []
    for path in [*central, *source]:
        stem = posixpath.splitext(posixpath.basename(path))[0]
        if stem not in stems and stem not in {"__init__", "index", "mod"}:
            stems.append(stem)
    label = "Top-level files" if folder == "/" else folder
    return f"{label}: {', '.join(stems[:2])}" if stems else label


def fallback_summary(files: list[str], key_symbols: list[str]) -> str:
    names = ", ".join(posixpath.basename(p) for p in files[:6]) + (
        f" and {len(files) - 6} more" if len(files) > 6 else ""
    )
    text = f"{len(files)} file{'s' if len(files) != 1 else ''}: {names}."
    if key_symbols:
        text += f" Main symbols: {', '.join(key_symbols[:5])}."
    return text


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


class KnowledgeGraphStore:
    """JSON files on disk, cached in memory until the file changes."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, KnowledgeGraph]] = {}

    def _file(self, repo_id: str) -> Path:
        return self.directory / f"{repo_id}.kg.json"

    def save(self, repo_id: str, kg: KnowledgeGraph) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self._file(repo_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(kg.to_json()))
        tmp.replace(self._file(repo_id))
        with self._lock:
            self._cache.pop(repo_id, None)

    def load(self, repo_id: str) -> KnowledgeGraph | None:
        path = self._file(repo_id)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        with self._lock:
            cached = self._cache.get(repo_id)
            if cached and cached[0] == mtime:
                return cached[1]
        try:
            kg = KnowledgeGraph.from_json(json.loads(path.read_text()))
        except (OSError, ValueError, TypeError, KeyError):
            return None
        with self._lock:
            self._cache[repo_id] = (mtime, kg)
        return kg

    def delete(self, repo_id: str) -> None:
        self._file(repo_id).unlink(missing_ok=True)
        with self._lock:
            self._cache.pop(repo_id, None)
