"""File-level dependency graph built from import statements.

Imports are resolved to real files in the repository using language-specific rules
(Python dotted/relative modules, JS/TS relative paths and ``@/`` aliases, Go package
directories, Java/Kotlin fully-qualified classes, C/C++ ``#include "..."``, Rust ``mod``).
Imports of external packages are ignored.
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
from collections import defaultdict
from pathlib import Path

from app.services.scanner import SourceFile

Graph = dict[str, dict[str, list[str]]]  # path -> {"imports": [...], "imported_by": [...]}


class _RepoIndex:
    def __init__(self, files: list[SourceFile]):
        self.paths = {f.path for f in files}
        self.py_modules: dict[str, str] = {}
        self.py_suffixes: dict[str, list[str]] = defaultdict(list)
        self.dirs: dict[str, list[str]] = defaultdict(list)
        for f in files:
            self.dirs[posixpath.dirname(f.path)].append(f.path)
            if f.extension == ".py":
                parts = f.path[:-3].split("/")
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                if not parts:
                    continue
                self.py_modules[".".join(parts)] = f.path
                for i in range(1, len(parts)):
                    self.py_suffixes[".".join(parts[i:])].append(f.path)

    # -- Python ------------------------------------------------------------
    def resolve_python(self, importer: str, dotted: str) -> str | None:
        if dotted in self.py_modules:
            return self.py_modules[dotted]
        candidates = [p for p in self.py_suffixes.get(dotted, []) if p != importer]
        if not candidates:
            return None
        importer_dir = posixpath.dirname(importer)
        if "." not in dotted:
            # A bare `import utils` only counts if the module lives in the importer's directory
            # or one of its ancestors (how a script's sys.path works); otherwise it's far more
            # likely a third-party / stdlib package that happens to share a name.
            def module_dir(p: str) -> str:
                return posixpath.dirname(posixpath.dirname(p) if p.endswith("/__init__.py") else p)

            ancestors = [
                p for p in candidates if importer_dir == module_dir(p) or importer_dir.startswith(module_dir(p) + "/")
            ]
            return max(ancestors, key=lambda p: len(module_dir(p))) if ancestors else None
        if len(candidates) == 1:
            return candidates[0]
        return max(candidates, key=lambda p: len(posixpath.commonprefix([p, importer])))

    # -- Path based languages ----------------------------------------------
    def resolve_path(self, base: str, extensions: tuple[str, ...]) -> str | None:
        base = posixpath.normpath(base)
        if base in self.paths:
            return base
        for ext in extensions:
            if base + ext in self.paths:
                return base + ext
        for ext in extensions:
            candidate = posixpath.join(base, "index" + ext)
            if candidate in self.paths:
                return candidate
        return None

    def resolve_suffix(self, suffix: str) -> str | None:
        matches = [p for p in self.paths if p == suffix or p.endswith("/" + suffix)]
        return min(matches, key=len) if matches else None


# ---------------------------------------------------------------------------
# Per-language extractors: return resolved repo paths
# ---------------------------------------------------------------------------


def _python_targets(file: SourceFile, index: _RepoIndex) -> list[str]:
    try:
        tree = ast.parse(file.content)
    except (SyntaxError, ValueError):
        return []

    # The package that relative imports are resolved against. For both `pkg/mod.py` and
    # `pkg/__init__.py` that is `pkg`.
    package = file.path[:-3].split("/")[:-1]

    targets: list[str] = []

    def add(dotted_candidates: list[str]) -> None:
        for dotted in dotted_candidates:
            if not dotted:
                continue
            resolved = index.resolve_python(file.path, dotted)
            if resolved:
                targets.append(resolved)
                return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                pieces = alias.name.split(".")
                add([".".join(pieces[:i]) for i in range(len(pieces), 0, -1)])
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                keep = len(package) - (node.level - 1)
                if keep < 0:
                    continue
                base = package[:keep]
                module = base + (node.module.split(".") if node.module else [])
                for alias in node.names:
                    candidates = [".".join(module + [alias.name]), ".".join(module)]
                    if not module:
                        candidates = [alias.name]
                    resolved = None
                    for dotted in candidates:
                        resolved = index.py_modules.get(dotted)
                        if resolved:
                            break
                    if resolved:
                        targets.append(resolved)
            elif node.module:
                for alias in node.names:
                    add([f"{node.module}.{alias.name}", node.module])
    return targets


_JS_IMPORT_RE = re.compile(
    r"""(?:import\s+(?:[\w*{}\s,$]+\s+from\s+)?|export\s+[\w*{}\s,$]+\s+from\s+|require\s*\(\s*|import\s*\(\s*)["']([^"'\n]+)["']"""
)
_JS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".vue", ".svelte", ".json", ".css", ".scss")


def _js_targets(file: SourceFile, index: _RepoIndex) -> list[str]:
    targets = []
    importer_dir = posixpath.dirname(file.path)
    for spec in _JS_IMPORT_RE.findall(file.content):
        spec = spec.split("?")[0]
        if spec.startswith("."):
            bases = [posixpath.join(importer_dir, spec)]
        elif spec.startswith(("@/", "~/")):
            bases = [posixpath.join("src", spec[2:]), spec[2:]]
        elif spec.startswith("/"):
            bases = [spec.lstrip("/")]
        else:
            continue  # bare specifier = npm package
        for base in bases:
            resolved = index.resolve_path(base, _JS_EXTENSIONS) or _ts_source_for_js(base, index)
            if resolved:
                targets.append(resolved)
                break
    return targets


# TypeScript ESM (moduleResolution node16/nodenext) imports the compiled name: `./options.js` means
# `./options.ts`. Map the JS extension to the TS sources it is compiled from.
_JS_TO_TS = {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}


def _ts_source_for_js(base: str, index: _RepoIndex) -> str | None:
    stem, ext = posixpath.splitext(base)
    return index.resolve_path(stem, _JS_TO_TS[ext]) if ext in _JS_TO_TS else None


_GO_BLOCK_RE = re.compile(r"import\s*\(([^)]*)\)", re.S)
_GO_SINGLE_RE = re.compile(r'import\s+(?:\w+\s+)?"([^"]+)"')
_GO_STRING_RE = re.compile(r'"([^"]+)"')


def _go_targets(file: SourceFile, index: _RepoIndex) -> list[str]:
    specs = _GO_SINGLE_RE.findall(file.content)
    for block in _GO_BLOCK_RE.findall(file.content):
        specs.extend(_GO_STRING_RE.findall(block))
    targets = []
    for spec in specs:
        for directory, members in index.dirs.items():
            if directory and (spec == directory or spec.endswith("/" + directory)):
                go_files = [m for m in members if m.endswith(".go") and not m.endswith("_test.go")]
                targets.extend(sorted(go_files)[:5])
                break
    return targets


_JVM_IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([\w.]+)\s*;?\s*$", re.M)


def _jvm_targets(file: SourceFile, index: _RepoIndex) -> list[str]:
    targets = []
    for spec in _JVM_IMPORT_RE.findall(file.content):
        pieces = spec.split(".")
        # Try the full name, then drop a trailing member (static imports / nested classes).
        for cut in (len(pieces), len(pieces) - 1):
            if cut < 2:
                break
            base = "/".join(pieces[:cut])
            resolved = index.resolve_suffix(base + ".java") or index.resolve_suffix(base + ".kt")
            if resolved:
                targets.append(resolved)
                break
    return targets


_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def _c_targets(file: SourceFile, index: _RepoIndex) -> list[str]:
    targets = []
    for spec in _INCLUDE_RE.findall(file.content):
        local = posixpath.normpath(posixpath.join(posixpath.dirname(file.path), spec))
        resolved = local if local in index.paths else index.resolve_suffix(spec)
        if resolved:
            targets.append(resolved)
    return targets


_RUST_MOD_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\s*;", re.M)


def _rust_targets(file: SourceFile, index: _RepoIndex) -> list[str]:
    directory = posixpath.dirname(file.path)
    stem = posixpath.splitext(posixpath.basename(file.path))[0]
    if stem not in {"main", "lib", "mod"}:
        directory = posixpath.join(directory, stem)
    targets = []
    for name in _RUST_MOD_RE.findall(file.content):
        for candidate in (posixpath.join(directory, f"{name}.rs"), posixpath.join(directory, name, "mod.rs")):
            if candidate in index.paths:
                targets.append(candidate)
                break
    return targets


_EXTRACTORS = {
    "python": _python_targets,
    "javascript": _js_targets,
    "typescript": _js_targets,
    "go": _go_targets,
    "java": _jvm_targets,
    "kotlin": _jvm_targets,
    "c": _c_targets,
    "cpp": _c_targets,
    "rust": _rust_targets,
}


def build_graph(files: list[SourceFile]) -> Graph:
    index = _RepoIndex(files)
    graph: Graph = {f.path: {"imports": [], "imported_by": []} for f in files}
    for file in files:
        extractor = _EXTRACTORS.get(file.language)
        if not extractor:
            continue
        for target in extractor(file, index):
            if target == file.path or target not in graph or target in graph[file.path]["imports"]:
                continue
            graph[file.path]["imports"].append(target)
            graph[target]["imported_by"].append(file.path)
    return graph


def related_files(paths: list[str], graph: Graph, depth: int = 1) -> list[str]:
    """Files within ``depth`` import hops of ``paths`` (excluding ``paths`` themselves)."""
    visited, frontier = set(paths), set(paths)
    for _ in range(depth):
        nxt: set[str] = set()
        for path in frontier:
            node = graph.get(path, {})
            nxt |= set(node.get("imports", [])) | set(node.get("imported_by", []))
        nxt -= visited
        visited |= nxt
        frontier = nxt
    return sorted(visited - set(paths))


def graph_summary(graph: Graph, focus: list[str], max_lines: int = 40) -> str:
    """Describe how the ``focus`` files connect to the rest of the repo (for the prompt)."""
    lines = []
    for path in dict.fromkeys(focus):
        edges = graph.get(path)
        if not edges:
            continue
        if edges["imports"]:
            lines.append(f"{path} imports: {', '.join(edges['imports'][:10])}")
        if edges["imported_by"]:
            lines.append(f"{path} is used by: {', '.join(edges['imported_by'][:10])}")
    return "\n".join(lines[:max_lines])


class GraphStore:
    def __init__(self, directory: Path):
        self.directory = directory

    def _file(self, repo_id: str) -> Path:
        return self.directory / f"{repo_id}.json"

    def save(self, repo_id: str, graph: Graph) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self._file(repo_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(graph))
        tmp.replace(self._file(repo_id))

    def load(self, repo_id: str) -> Graph:
        try:
            return json.loads(self._file(repo_id).read_text())
        except (OSError, json.JSONDecodeError):
            return {}

    def delete(self, repo_id: str) -> None:
        self._file(repo_id).unlink(missing_ok=True)
