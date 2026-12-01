"""Keeping indexes fresh: re-index a repository when its branch gets new commits.

Two triggers, both optional:

* **Polling**: every ``AUTO_UPDATE_MINUTES`` a background thread asks GitHub for the head commit of
  each indexed branch (``git ls-remote``: one small request, no clone) and re-indexes the ones that
  moved. Re-indexing is incremental, so a small push takes seconds.
* **Webhook**: a GitHub push webhook pointed at ``/api/webhooks/github`` and signed with
  ``GITHUB_WEBHOOK_SECRET`` triggers the same thing immediately.

A repository keeps answering from its current index while the new one is built.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import Settings
from app.services.cloning import _authenticated_url
from app.services.indexer import Indexer
from app.services.registry import RepoRecord, RepoRegistry, now_iso
from app.services.repo_url import RepoRef, parse_repo_url

log = logging.getLogger(__name__)

Head = Callable[[RepoRef, str | None, str | None], str | None]


def remote_head(ref: RepoRef, branch: str | None, token: str | None) -> str | None:
    """The commit a branch (or the default branch) points at on GitHub, or None if it can't be read."""
    target = f"refs/heads/{branch}" if branch else "HEAD"
    try:
        result = subprocess.run(
            ["git", "ls-remote", _authenticated_url(ref, token), target],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        # Never log the token, which is part of the URL.
        log.warning("Couldn't check %s for new commits: %s", ref.full_name, type(exc).__name__)
        return None
    for line in result.stdout.splitlines():
        sha, _, name = line.partition("\t")
        if name.strip() == target and len(sha) == 40:
            return sha
    return None


@dataclass
class CheckResult:
    repo_id: str
    remote_commit: str | None
    updating: bool
    reason: str  # updated | up-to-date | busy | unreachable | off

    def to_dict(self) -> dict:
        return {
            "repo_id": self.repo_id,
            "remote_commit": self.remote_commit,
            "updating": self.updating,
            "reason": self.reason,
        }


class Updater:
    def __init__(self, settings: Settings, registry: RepoRegistry, indexer: Indexer, head: Head = remote_head):
        self.settings = settings
        self.registry = registry
        self.indexer = indexer
        self.head = head
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- one repository ----------------------------------------------------------
    def update_to(self, record: RepoRecord, commit: str | None, respect_toggle: bool = True) -> CheckResult:
        """Re-index ``record`` if ``commit`` is new. Shared by polling, the webhook and "check now"."""
        if respect_toggle and not record.auto_update:
            return CheckResult(record.id, commit, False, "off")
        if commit is None:
            return CheckResult(record.id, None, False, "unreachable")
        if record.is_busy:
            return CheckResult(record.id, commit, True, "busy")
        if commit == record.commit:
            return CheckResult(record.id, commit, False, "up-to-date")
        log.info("%s has new commits (%s -> %s); re-indexing", record.full_name, (record.commit or "?")[:7], commit[:7])
        self.indexer.submit(record.url, force=True)
        return CheckResult(record.id, commit, True, "updated")

    def check(self, record: RepoRecord, respect_toggle: bool = True) -> CheckResult:
        """Ask GitHub for the branch's head commit and re-index if it moved."""
        if respect_toggle and not record.auto_update:
            return CheckResult(record.id, None, False, "off")
        commit = self.head(parse_repo_url(record.url), record.branch, self.settings.github_token)
        self.registry.update(record.id, last_checked_at=now_iso())
        current = self.registry.get(record.id) or record
        return self.update_to(current, commit, respect_toggle)

    def check_all(self) -> list[CheckResult]:
        results = []
        for record in self.registry.list():
            if record.has_index and record.auto_update and not record.is_busy:
                if self._stop.is_set():
                    break
                results.append(self.check(record))
        return results

    # -- background polling ----------------------------------------------------------
    def start(self) -> None:
        minutes = self.settings.auto_update_minutes
        if minutes <= 0 or self._thread:
            return
        self._thread = threading.Thread(target=self._loop, args=(minutes * 60,), name="auto-update", daemon=True)
        self._thread.start()

    def _loop(self, interval: float) -> None:
        # The first check waits one interval, so starting the server doesn't hit GitHub at once.
        while not self._stop.wait(interval):
            try:
                self.check_all()
            except Exception:  # noqa: BLE001 - keep polling
                log.exception("Checking for new commits failed")

    def stop(self) -> None:
        self._stop.set()


# ---------------------------------------------------------------------------
# GitHub webhooks
# ---------------------------------------------------------------------------


def valid_signature(secret: str, body: bytes, header: str | None) -> bool:
    """Check GitHub's ``X-Hub-Signature-256`` (HMAC-SHA256 of the raw body) in constant time."""
    if not header or not header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)
