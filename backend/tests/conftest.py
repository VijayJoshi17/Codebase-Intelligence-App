from __future__ import annotations

import hashlib
import math
import shutil
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.cloning import ClonedRepo
from app.services.container import build_services
from app.services.keyword_search import tokenize

DIM = 64


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: similar text -> similar vectors."""

    def __init__(self):
        self.document_calls = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * DIM
        for token in tokenize(text):
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec] if any(vec) else [1.0 / math.sqrt(DIM)] * DIM

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def stream(self, system, history, prompt):
        if system.startswith("You grade answers"):
            yield '{"score": 2, "reason": "Matches the reference."}'
            return
        if system.startswith("You prepare a search"):
            self.plan_prompts = getattr(self, "plan_prompts", []) + [prompt]
            follow_up = prompt.split("Follow-up question: ")[1].split("\n")[0]
            yield getattr(self, "plan_reply", None) or f"Question: {follow_up}\nTerms: slugify authenticate_user"
            return
        if system.startswith("You rewrite follow-up questions"):
            self.rewrite_prompts = getattr(self, "rewrite_prompts", []) + [prompt]
            # Default: the follow-up is already standalone, so echo it back.
            yield getattr(self, "rewrite_reply", None) or prompt.split("Follow-up question: ")[1].split("\n")[0]
            return
        if system.startswith("You describe one part of a codebase"):
            self.summary_prompts = getattr(self, "summary_prompts", []) + [prompt]
            yield "Title: Authentication helpers\n"
            yield "Summary: Checks user passwords using slug helpers."
            return
        self.calls.append({"system": system, "history": history, "prompt": prompt})
        yield "The answer "
        yield "is in `pkg/core.py:1-5`."


SAMPLE_REPO = {
    "README.md": "# Sample\n\nA tiny project.\n\n## Usage\n\nRun `python -m pkg.main`.\n",
    "pkg/__init__.py": "",
    "pkg/core.py": (
        "import os\n\n"
        "from pkg.utils import slugify\n\n\n"
        "def authenticate_user(name, password):\n"
        '    """Check the password."""\n'
        "    return slugify(name) == password\n"
    ),
    "pkg/utils.py": "def slugify(text):\n    return text.lower().replace(' ', '-')\n",
    "pkg/main.py": "from .core import authenticate_user\n\nprint(authenticate_user('a', 'a'))\n",
    "web/app.ts": "import { api } from './api';\n\nexport function start() {\n  return api();\n}\n",
    "web/api.ts": "export const api = () => fetch('/x');\n",
    "node_modules/dep/index.js": "module.exports = 1;\n",
    "package-lock.json": "{}\n",
}


def write_repo(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    return write_repo(tmp_path / "sample", SAMPLE_REPO)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return replace(
        Settings(),
        data_dir=tmp_path / "data",
        llm_provider="auto",
        gemini_api_key=None,
        generation_model_override=None,
        embedding_model_override=None,
        embedding_batch_size=3,
        expand_queries=False,  # tests that use query expansion turn it on themselves
    )


@pytest.fixture
def fake_clone(sample_repo: Path, tmp_path: Path):
    calls = []

    @contextmanager
    def clone(ref, token=None, revision=None):
        calls.append(ref)
        target = tmp_path / f"clone-{len(calls)}"
        shutil.copytree(sample_repo, target)
        try:
            yield ClonedRepo(path=target, commit="abc123", branch="main")
        finally:
            shutil.rmtree(target, ignore_errors=True)

    clone.calls = calls
    return clone


@pytest.fixture
def services(settings, fake_clone):
    return build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=fake_clone)


@pytest.fixture
def client(settings, services):
    with TestClient(create_app(settings, services)) as test_client:
        yield test_client


def wait_for_status(client: TestClient, repo_id: str, statuses=("ready", "failed"), timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/repos/{repo_id}").json()
        if data["status"] in statuses:
            return data
        time.sleep(0.05)
    raise AssertionError(f"repo {repo_id} never reached {statuses}")
