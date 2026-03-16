import re
import os
import json
import ast

# Graph stored as adjacency dict: {file -> set of files it imports}
# Persisted as JSON alongside chromadb


def _python_imports(path: str, content: str) -> list[str]:
    """Extract imported module names from Python source."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module.split(".")[0])
    return names


def _generic_imports(content: str) -> list[str]:
    """Regex-based import extraction for JS/TS/Java/Go etc."""
    patterns = [
        r'import\s+.*?from\s+["\']([^"\']+)["\']',   # JS/TS: import x from 'y'
        r'require\s*\(\s*["\']([^"\']+)["\']\s*\)',   # JS: require('y')
        r'import\s+"([^"]+)"',                         # Go: import "pkg"
        r'import\s+([a-zA-Z_][\w.]+)',                 # Java: import com.foo.Bar
    ]
    names = []
    for p in patterns:
        names.extend(re.findall(p, content))
    return names


def build_graph(files: list[dict]) -> dict:
    """
    Returns a graph dict: {path -> {"imports": [...], "imported_by": [...]}}
    Edges are resolved to actual file paths in the repo where possible.
    """
    # Map module/basename -> actual path for resolution
    path_index = {}
    for f in files:
        base = os.path.splitext(os.path.basename(f["path"]))[0].lower()
        path_index.setdefault(base, []).append(f["path"])

    graph = {f["path"]: {"imports": [], "imported_by": []} for f in files}

    for f in files:
        path, content = f["path"], f["content"]
        ext = os.path.splitext(path)[-1].lower()

        raw_imports = _python_imports(path, content) if ext == ".py" else _generic_imports(content)

        for name in raw_imports:
            # Try to resolve to an actual file in the repo
            key = name.split("/")[-1].split(".")[-1].lower()
            resolved = path_index.get(key, [])
            for target in resolved:
                if target != path and target not in graph[path]["imports"]:
                    graph[path]["imports"].append(target)
                    graph[target]["imported_by"].append(path)

    return graph


def save_graph(graph: dict, repo_id: str, db_path: str = ".chromadb"):
    os.makedirs(db_path, exist_ok=True)
    with open(os.path.join(db_path, f"{repo_id}_graph.json"), "w") as f:
        json.dump(graph, f)


def load_graph(repo_id: str, db_path: str = ".chromadb") -> dict:
    fpath = os.path.join(db_path, f"{repo_id}_graph.json")
    if not os.path.exists(fpath):
        return {}
    with open(fpath) as f:
        return json.load(f)


def get_related_files(paths: list[str], graph: dict, depth: int = 1) -> list[str]:
    """Return files connected to `paths` within `depth` hops."""
    visited = set(paths)
    frontier = set(paths)
    for _ in range(depth):
        next_frontier = set()
        for p in frontier:
            node = graph.get(p, {})
            neighbors = set(node.get("imports", [])) | set(node.get("imported_by", []))
            next_frontier |= neighbors - visited
        visited |= next_frontier
        frontier = next_frontier
    return list(visited - set(paths))


def graph_summary(graph: dict) -> str:
    """Compact text summary of file relationships for prompt injection."""
    lines = []
    for path, edges in graph.items():
        if edges["imports"]:
            lines.append(f"{path} → imports: {', '.join(edges['imports'])}")
        if edges["imported_by"]:
            lines.append(f"{path} ← used by: {', '.join(edges['imported_by'])}")
    return "\n".join(lines[:60])  # cap to avoid huge prompts
