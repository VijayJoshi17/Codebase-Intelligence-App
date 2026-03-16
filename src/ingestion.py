import os
import shutil
import tempfile
from pathlib import Path
from git import Repo

SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs",
    ".cpp", ".c", ".h", ".cs", ".rb", ".php", ".swift", ".kt",
    ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".env.example",
    ".html", ".css", ".sh", ".dockerfile",
}

IGNORED_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", ".next", "coverage", ".mypy_cache",
}


def clone_repo(repo_url: str, target_dir: str) -> str:
    """Clone a GitHub repo into target_dir and return the path."""
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
    Repo.clone_from(repo_url, target_dir)
    return target_dir


def scan_files(repo_path: str) -> list[dict]:
    """Walk the repo and return a list of {path, content} dicts for supported files."""
    files = []
    root = Path(repo_path)

    for file_path in root.rglob("*"):
        if file_path.is_dir():
            continue
        if any(part in IGNORED_DIRS for part in file_path.parts):
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if content.strip():
                files.append({
                    "path": str(file_path.relative_to(root)),
                    "content": content,
                })
        except Exception:
            continue

    return files
