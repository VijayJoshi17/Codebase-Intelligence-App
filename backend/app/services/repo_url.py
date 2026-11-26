"""Parsing and validation of GitHub repository URLs.

Only public-style ``https://github.com/<owner>/<repo>`` URLs are accepted. This blocks
``file://``, ``ssh://``, local paths and other hosts from ever reaching ``git clone``.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from app.core.errors import InvalidRepoUrl

_OWNER = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
_REPO = r"[A-Za-z0-9._-]{1,100}"
_URL_RE = re.compile(
    rf"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>{_OWNER})/(?P<repo>{_REPO}?)(?:\.git)?/?"
    rf"(?:(?:tree|blob)/[^\s]*)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RepoRef:
    owner: str
    name: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.name}"

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}.git"

    @property
    def web_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}"

    @property
    def repo_id(self) -> str:
        """Stable, collision-resistant ID that is also a valid ChromaDB collection name.

        Chroma requires 3-63 chars of ``[a-zA-Z0-9._-]`` starting and ending with an
        alphanumeric character.
        """
        digest = hashlib.sha1(self.full_name.lower().encode()).hexdigest()[:8]
        slug = re.sub(r"[^a-z0-9]+", "-", self.full_name.lower()).strip("-")[:48].strip("-")
        return f"{slug}-{digest}" if slug else f"repo-{digest}"


_SHORTHAND_RE = re.compile(rf"^(?P<owner>{_OWNER})/(?P<repo>{_REPO})$")


def parse_repo_url(url: str) -> RepoRef:
    candidate = (url or "").strip()
    match = _SHORTHAND_RE.match(candidate) or _URL_RE.match(candidate)
    if not match:
        raise InvalidRepoUrl("Expected a GitHub repository URL like https://github.com/owner/repo")
    owner, name = match.group("owner"), match.group("repo")
    if name.lower().endswith(".git"):
        name = name[:-4]
    if not name or name in {".", ".."}:
        raise InvalidRepoUrl("Repository name is missing from the URL")
    return RepoRef(owner=owner, name=name)
