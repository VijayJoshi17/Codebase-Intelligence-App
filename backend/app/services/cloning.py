"""Shallow-cloning repositories into temporary directories that are always cleaned up."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from git import GitCommandError, Repo

from app.core.errors import CloneError
from app.services.repo_url import RepoRef


@dataclass(frozen=True)
class ClonedRepo:
    path: Path
    commit: str
    branch: str | None


def _authenticated_url(ref: RepoRef, token: str | None) -> str:
    if not token:
        return ref.clone_url
    return f"https://x-access-token:{token}@github.com/{ref.owner}/{ref.name}.git"


@contextmanager
def cloned_repo(ref: RepoRef, token: str | None = None) -> Iterator[ClonedRepo]:
    """Clone ``ref`` (depth 1) into a temp dir, yield it, then delete the directory."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="codeintel-"))
    try:
        try:
            repo = Repo.clone_from(
                _authenticated_url(ref, token),
                tmp_dir,
                depth=1,
                single_branch=True,
                env={"GIT_TERMINAL_PROMPT": "0"},
            )
        except GitCommandError as exc:
            # Never leak the token through the error message.
            message = str(exc.stderr or exc).replace(token or "\0", "***").strip()
            raise CloneError(f"Could not clone {ref.full_name}: {message[-300:]}") from exc

        try:
            branch = repo.active_branch.name
        except TypeError:  # detached HEAD
            branch = None
        yield ClonedRepo(path=tmp_dir, commit=repo.head.commit.hexsha, branch=branch)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
