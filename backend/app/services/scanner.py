"""Walks a checked-out repository and returns the source files worth indexing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Extension -> language name (also used for syntax highlighting on the frontend).
LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".jsx": "javascript",
    ".tsx": "typescript",
    ".java": "java",
    ".kt": "kotlin",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "bash",
    ".sql": "sql",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "plaintext",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "ini",
    ".ini": "ini",
    ".html": "xml",
    ".vue": "xml",
    ".svelte": "xml",
    ".css": "css",
    ".scss": "scss",
    # More languages: chunked and graphed with tree-sitter (see app/services/syntax.py). The
    # value is the highlight.js name; ones the frontend can't highlight are shown as plain text.
    ".pyi": "python",
    ".mts": "typescript",
    ".cts": "typescript",
    ".kts": "kotlin",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".m": "objectivec",
    ".mm": "objectivec",
    ".dart": "dart",
    ".lua": "lua",
    ".ex": "elixir",
    ".exs": "elixir",
    ".erl": "erlang",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".clj": "clojure",
    ".zig": "zig",
    ".sol": "solidity",
    ".r": "r",
    ".jl": "julia",
    ".pl": "perl",
    ".pm": "perl",
    ".groovy": "groovy",
    ".gradle": "groovy",
    ".fs": "fsharp",
    ".nim": "nim",
    ".rake": "ruby",
    ".bash": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".tf": "hcl",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".gql": "graphql",
}

# Files without a useful extension that are still worth indexing.
SPECIAL_FILENAMES: dict[str, str] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    ".env.example": "bash",
    "procfile": "plaintext",
}

IGNORED_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "dist",
    "build",
    "out",
    ".next",
    ".nuxt",
    "coverage",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    "target",
    "vendor",
    ".idea",
    ".vscode",
    ".gradle",
    "bower_components",
    "site-packages",
}

# Generated / lock files that only add noise to retrieval.
IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
    "cargo.lock",
    "composer.lock",
    "gemfile.lock",
    "go.sum",
    "uv.lock",
    "bun.lockb",
}

MINIFIED_SUFFIXES = (".min.js", ".min.css", ".bundle.js", ".map")


@dataclass(frozen=True)
class SourceFile:
    path: str  # POSIX-style path relative to the repo root
    content: str
    language: str

    @property
    def extension(self) -> str:
        return os.path.splitext(self.path)[1].lower()


def detect_language(filename: str) -> str | None:
    lower = filename.lower()
    if lower in SPECIAL_FILENAMES:
        return SPECIAL_FILENAMES[lower]
    if lower.startswith("dockerfile"):
        return "dockerfile"
    return LANGUAGES.get(os.path.splitext(lower)[1])


def _looks_minified(content: str) -> bool:
    lines = content.splitlines() or [""]
    longest = max(len(line) for line in lines)
    return longest > 2000 or (len(lines) < 5 and len(content) > 5000)


def scan_files(repo_path: str | Path, max_file_bytes: int = 200_000) -> list[SourceFile]:
    """Return indexable text files, skipping vendored, generated, binary and huge files."""
    root = Path(repo_path)
    files: list[SourceFile] = []

    for dirpath, dirnames, filenames in os.walk(root):
        # Prune ignored directories in place so os.walk never descends into them.
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not d.startswith(".git"))
        for filename in sorted(filenames):
            lower = filename.lower()
            if lower in IGNORED_FILENAMES or lower.endswith(MINIFIED_SUFFIXES):
                continue
            language = detect_language(filename)
            if language is None:
                continue

            file_path = Path(dirpath) / filename
            try:
                if file_path.is_symlink() or file_path.stat().st_size > max_file_bytes:
                    continue
                raw = file_path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:8000]:  # binary
                continue

            content = raw.decode("utf-8", errors="ignore")
            if not content.strip() or _looks_minified(content):
                continue

            files.append(SourceFile(path=file_path.relative_to(root).as_posix(), content=content, language=language))

    return files
