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


_NOT_FOUND_HINTS = ("not found", "authentication failed", "could not read username", "invalid username or token")


def describe_clone_error(full_name: str, stderr: str, has_token: bool) -> str:
    """Turn git's stderr into a message a person can act on."""
    lowered = stderr.lower()
    if any(hint in lowered for hint in _NOT_FOUND_HINTS):
        if has_token:
            return f"Couldn't clone {full_name}. Check the name, and that GITHUB_TOKEN can read this repository."
        return f"Couldn't find {full_name} on GitHub. Check the name. If it's private, set GITHUB_TOKEN on the server."
    if "could not resolve host" in lowered or "unable to access" in lowered:
        return f"Couldn't reach GitHub to clone {full_name}. Check the server's internet connection."
    detail = stderr.strip().splitlines()[-1] if stderr.strip() else "unknown error"
    return f"Couldn't clone {full_name}: {detail[-200:]}"


def _authenticated_url(ref: RepoRef, token: str | None) -> str:
    if not token:
        return ref.clone_url
    return f"https://x-access-token:{token}@github.com/{ref.owner}/{ref.name}.git"


@contextmanager
def cloned_repo(
    ref: RepoRef, token: str | None = None, revision: str | None = None, depth: int = 1
) -> Iterator[ClonedRepo]:
    """Clone the last ``depth`` commits of ``ref`` into a temp dir, yield it, then delete the directory.

    ``revision`` optionally selects a branch or tag instead of the default branch.
    """
    tmp_dir = Path(tempfile.mkdtemp(prefix="codeintel-"))
    try:
        try:
            repo = Repo.clone_from(
                _authenticated_url(ref, token),
                tmp_dir,
                depth=max(1, depth),
                single_branch=True,
                **({"branch": revision} if revision else {}),
                env={"GIT_TERMINAL_PROMPT": "0"},
            )
        except GitCommandError as exc:
            # Never leak the token through the error message.
            stderr = str(exc.stderr or exc).replace(token or "\0", "***")
            raise CloneError(describe_clone_error(ref.full_name, stderr, bool(token))) from exc

        try:
            branch = repo.active_branch.name
        except TypeError:  # detached HEAD
            branch = None
        yield ClonedRepo(path=tmp_dir, commit=repo.head.commit.hexsha, branch=branch)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
