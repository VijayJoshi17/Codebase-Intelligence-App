"""Git history: which commits wrote the code, so answers can say *why* it is the way it is.

The checkout is deleted after indexing, so history is captured while it exists:

* ``git log`` over the last ``GIT_HISTORY_COMMITS`` commits: each commit's message, author, date
  and the files it touched;
* ``git blame`` of each source file at the indexed commit, kept as runs of lines with the commit
  that last changed them. Lines older than the window are attributed to no commit ("older").

From those, any line range (a function, a citation) maps to the commits that produced its current
lines, with how many lines each wrote. Collection is best-effort: if git or the clone can't
provide history, indexing carries on without it.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

MAX_BODY_CHARS = 1200
_SEP_FIELD, _SEP_RECORD = "\x1f", "\x1e"
_HISTORY_INTENT_RE = re.compile(
    r"\b(why|when|who|history|histories|changed?|changes|introduc\w*|added|removed|rewr\w*|refactor\w*|commits?|"
    r"authors?|blame|origin(al)?|reason|decision|regress\w*|since)\b",
    re.I,
)


def wants_history(question: str) -> bool:
    """Questions about why, when or by whom code came to be."""
    return bool(_HISTORY_INTENT_RE.search(question))


@dataclass
class Commit:
    sha: str
    author: str
    date: str  # ISO 8601
    subject: str
    body: str = ""
    files: list[str] = field(default_factory=list)


@dataclass
class RepoHistory:
    window: int  # how many commits were read
    complete: bool  # the repository has no older commits than these
    commits: dict[str, Commit] = field(default_factory=dict)
    blame: dict[str, list[tuple[int, int, str | None]]] = field(default_factory=dict)  # path -> (start, end, sha)

    # -- queries -----------------------------------------------------------------
    def lines_by_commit(self, path: str, start: int, end: int) -> list[tuple[Commit | None, int]]:
        """Commits that last changed lines ``start``-``end`` of ``path``, most lines first.

        ``None`` stands for lines last changed before the history window.
        """
        counts: dict[str | None, int] = {}
        for run_start, run_end, sha in self.blame.get(path, []):
            overlap = min(end, run_end) - max(start, run_start) + 1
            if overlap > 0:
                counts[sha] = counts.get(sha, 0) + overlap
        out = [(self.commits.get(sha) if sha else None, n) for sha, n in counts.items()]
        return sorted(out, key=lambda item: (-item[1], item[0].date if item[0] else ""))

    def file_commits(self, path: str, limit: int = 10) -> list[Commit]:
        """The most recent commits that touched ``path``, newest first."""
        hits = [c for c in self.commits.values() if path in c.files]
        return sorted(hits, key=lambda c: c.date, reverse=True)[:limit]

    def has(self, path: str) -> bool:
        return path in self.blame or any(path in c.files for c in self.commits.values())

    # -- persistence -------------------------------------------------------------
    def to_json(self) -> dict:
        return {
            "window": self.window,
            "complete": self.complete,
            "commits": {
                c.sha: {"author": c.author, "date": c.date, "subject": c.subject, "body": c.body, "files": c.files}
                for c in self.commits.values()
            },
            "blame": {p: [list(r) for r in runs] for p, runs in self.blame.items()},
        }

    @classmethod
    def from_json(cls, data: dict) -> RepoHistory:
        commits = {sha: Commit(sha=sha, **c) for sha, c in data.get("commits", {}).items()}
        blame = {p: [(r[0], r[1], r[2]) for r in runs] for p, runs in data.get("blame", {}).items()}
        return cls(window=data.get("window", 0), complete=data.get("complete", False), commits=commits, blame=blame)


# ---------------------------------------------------------------------------
# Collection (runs against the checkout while it exists)
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str, timeout: float = 60.0) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"},
        check=True,
    )
    return result.stdout


LOG_FORMAT = f"{_SEP_RECORD}%H{_SEP_FIELD}%an{_SEP_FIELD}%aI{_SEP_FIELD}%s{_SEP_FIELD}%b{_SEP_FIELD}"


def parse_log(text: str) -> list[Commit]:
    """Parse ``git log --format=LOG_FORMAT --name-only`` output.

    Each record starts with the record separator, so the file names git prints after a commit's
    message stay with that commit.
    """
    commits = []
    for record in text.split(_SEP_RECORD):
        parts = record.split(_SEP_FIELD)
        if len(parts) < 6:
            continue
        sha, author, date, subject, body, files = parts[0].strip(), parts[1], parts[2], parts[3], parts[4], parts[5]
        commits.append(
            Commit(
                sha=sha,
                author=author.strip(),
                date=date.strip(),
                subject=subject.strip(),
                body=body.strip()[:MAX_BODY_CHARS],
                files=[f.strip() for f in files.splitlines() if f.strip()],
            )
        )
    return commits


def parse_blame(text: str, boundary_is_older: bool = True) -> list[tuple[int, int, str | None]]:
    """Parse ``git blame --porcelain`` into runs of (start, end, sha).

    In a shallow clone the oldest fetched commit is a "boundary" that git blames for every older
    line, so those lines become ``None`` (older than the window). In a complete history the only
    boundary is the repository's first commit, which really did write its lines.
    """
    runs: list[tuple[int, int, str | None]] = []
    boundary: set[str] = set()
    sha = None
    final = 0
    for line in text.splitlines():
        if line.startswith("\t"):
            if sha is None:
                continue
            owner = None if (boundary_is_older and sha in boundary) else sha
            if runs and runs[-1][2] == owner and runs[-1][1] == final - 1:
                runs[-1] = (runs[-1][0], final, owner)
            else:
                runs.append((final, final, owner))
            continue
        parts = line.split(" ")
        if len(parts) >= 3 and len(parts[0]) == 40 and all(c in "0123456789abcdef" for c in parts[0]):
            sha, final = parts[0], int(parts[2])
        elif line == "boundary" and sha:
            boundary.add(sha)
    return runs


def collect_history(repo: Path, paths: list[str], max_commits: int, budget_seconds: float = 90.0) -> RepoHistory | None:
    """Read history from a checkout. Returns None when the directory isn't a git repository."""
    if max_commits <= 0 or not (repo / ".git").exists():
        return None
    try:
        log_text = _git(
            repo,
            "log",
            f"-n{max_commits}",
            "--no-merges",
            f"--format={LOG_FORMAT}",
            "--name-only",
        )
        total = int(_git(repo, "rev-list", "--count", "HEAD").strip() or 0)
        shallow = (repo / ".git" / "shallow").exists()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        log.warning("Reading git history failed: %s", exc)
        return None
    commits = parse_log(log_text)
    history = RepoHistory(
        window=max_commits,
        complete=not shallow and total <= max_commits,
        commits={c.sha: c for c in commits},
    )

    # Blame the files history touched (others are older than the window: all "older").
    touched = {f for c in commits for f in c.files}
    deadline = time.monotonic() + budget_seconds
    for path in paths:
        if path not in touched:
            continue
        if time.monotonic() > deadline:
            log.warning("Stopped blaming files after %.0fs; history is partial", budget_seconds)
            break
        try:
            text = _git(repo, "blame", "--porcelain", "-w", "HEAD", "--", path, timeout=30.0)
            runs = parse_blame(text, boundary_is_older=not history.complete)
        except (OSError, subprocess.SubprocessError) as exc:
            log.debug("Blame of %s failed: %s", path, exc)
            continue
        history.blame[path] = runs
    # Commits only seen through blame (outside the --no-merges log) still need their message.
    missing = {sha for runs in history.blame.values() for *_, sha in runs if sha and sha not in history.commits}
    for sha in list(missing)[:200]:
        try:
            extra = parse_log(_git(repo, "show", "-s", f"--format={LOG_FORMAT}", sha))
        except (OSError, subprocess.SubprocessError):
            continue
        for c in extra:
            history.commits[c.sha] = c
    return history


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _short(c: Commit) -> str:
    return f"{c.sha[:7]} {c.date[:10]} {c.author}: {c.subject}"


def render_range(
    history: RepoHistory, path: str, start: int, end: int, label: str | None = None, body: bool = True
) -> str:
    """Text for the model or an MCP client: who wrote these lines, in which commits, and why."""
    title = f"{label} ({path}:{start}-{end})" if label else f"{path}:{start}-{end}"
    rows = history.lines_by_commit(path, start, end)
    if not rows:
        recent = history.file_commits(path, 5)
        if not recent:
            return f"No history recorded for {title}."
        return f"No line-level history for {title}. Recent commits to the file:\n" + "\n".join(
            f"- {_short(c)}" for c in recent
        )
    total = sum(n for _, n in rows)
    out = [f"History of {title}, by who last changed each line:"]
    for commit, n in rows[:8]:
        share = f"{n} of {total} lines"
        if commit is None:
            out.append(f"- {share}: older than the last {history.window} commits")
            continue
        out.append(f"- {share}: {_short(commit)}")
        if body and commit.body:
            text = " ".join(commit.body.split())
            out.append(f"    {text[:400]}{'…' if len(text) > 400 else ''}")
    return "\n".join(out)


class HistoryStore:
    def __init__(self, directory: Path):
        self.directory = directory

    def _file(self, repo_id: str) -> Path:
        return self.directory / f"{repo_id}.history.json"

    def save(self, repo_id: str, history: RepoHistory | None) -> None:
        if history is None:
            self.delete(repo_id)
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self._file(repo_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(history.to_json()))
        tmp.replace(self._file(repo_id))

    def load(self, repo_id: str) -> RepoHistory | None:
        try:
            return RepoHistory.from_json(json.loads(self._file(repo_id).read_text()))
        except (OSError, json.JSONDecodeError, TypeError, KeyError):
            return None

    def delete(self, repo_id: str) -> None:
        self._file(repo_id).unlink(missing_ok=True)
