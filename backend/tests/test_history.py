import json
import os
import shutil
import subprocess
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.mcp_server import CodeIndex
from app.services.agent import CodeTools
from app.services.cloning import ClonedRepo
from app.services.container import build_services
from app.services.history import (
    HistoryStore,
    collect_history,
    parse_blame,
    parse_log,
    render_range,
    wants_history,
)
from tests.conftest import FakeEmbedder, FakeGenerator, wait_for_status

ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "Ada",
    "GIT_AUTHOR_EMAIL": "ada@example.com",
    "GIT_COMMITTER_NAME": "Ada",
    "GIT_COMMITTER_EMAIL": "ada@example.com",
    "GIT_CONFIG_GLOBAL": "/dev/null",
}

V1 = "def sign(value):\n    return value\n\n\ndef verify(value, sig):\n    return sign(value) == sig\n"
V2 = (
    "def sign(value):\n"
    "    # HMAC instead of returning the value unchanged\n"
    "    return hmac_digest(value)\n"
    "\n"
    "\n"
    "def verify(value, sig):\n"
    "    return sign(value) == sig\n"
    "\n"
    "\n"
    "def hmac_digest(value):\n"
    "    return value[::-1]\n"
)


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=ENV).stdout


@pytest.fixture
def source_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "signer-src"
    (repo / "pkg").mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    (repo / "pkg" / "signer.py").write_text(V1)
    (repo / "README.md").write_text("# Signer\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "Add a signer", "-m", "First version, no crypto yet.")
    (repo / "pkg" / "signer.py").write_text(V2)
    git(repo, "commit", "-q", "-am", "Sign with HMAC", "-m", "Returning the value let anyone forge a signature.")
    return repo


def test_parsers():
    log = "\x1eabc123\x1fAda\x1f2024-01-02T03:04:05+00:00\x1fFix it\x1fBecause.\n\x1f\n\npkg/a.py\npkg/b.py\n"
    [c] = parse_log(log)
    assert (c.sha, c.author, c.subject, c.body, c.files) == (
        "abc123",
        "Ada",
        "Fix it",
        "Because.",
        ["pkg/a.py", "pkg/b.py"],
    )
    sha1, sha2 = "a" * 40, "b" * 40
    blame = (
        f"{sha1} 1 1 2\nauthor Ada\nboundary\nfilename x.py\n\tline one\n{sha1} 2 2\n\tline two\n"
        f"{sha2} 3 3 1\nauthor Bo\nfilename x.py\n\tline three\n"
    )
    assert parse_blame(blame) == [(1, 2, None), (3, 3, sha2)]  # boundary commit = older than the window
    assert parse_blame(blame, boundary_is_older=False)[0] == (1, 2, sha1)  # the first commit of a full history


def test_wants_history():
    assert wants_history("Why does sign use HMAC?") and wants_history("when was verify added")
    assert not wants_history("How does verify work?")


def test_collect_history_attributes_lines_to_commits(source_repo: Path):
    history = collect_history(source_repo, ["pkg/signer.py"], 50)
    assert history and history.complete
    subjects = {c.subject for c in history.commits.values()}
    assert subjects == {"Add a signer", "Sign with HMAC"}
    rows = history.lines_by_commit("pkg/signer.py", 1, 3)  # sign()
    assert rows[0][0].subject == "Sign with HMAC" and rows[0][1] == 2
    assert {c.subject for c, _ in rows} == {"Sign with HMAC", "Add a signer"}
    text = render_range(history, "pkg/signer.py", 1, 3, "sign")
    assert "Sign with HMAC" in text and "let anyone forge" in text
    assert [c.subject for c in history.file_commits("pkg/signer.py")] == ["Sign with HMAC", "Add a signer"]


def test_shallow_clone_marks_older_lines(source_repo: Path, tmp_path: Path):
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{source_repo}", str(shallow)], check=True, env=ENV)
    history = collect_history(shallow, ["pkg/signer.py"], 1)
    assert history and not history.complete
    rows = history.lines_by_commit("pkg/signer.py", 1, 11)
    assert all(c is None for c, _ in rows)  # the only commit is the boundary: everything is "older"
    assert "older than the last 1 commits" in render_range(history, "pkg/signer.py", 1, 11)


def test_no_history_without_git(tmp_path: Path):
    assert collect_history(tmp_path, [], 10) is None


# --- through the app -----------------------------------------------------------


@pytest.fixture
def app_with_history(settings, source_repo, tmp_path):
    @contextmanager
    def clone(ref, token=None, revision=None):
        target = tmp_path / "clone"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(source_repo, target)  # keeps .git, like the real clone
        try:
            yield ClonedRepo(path=target, commit=git(source_repo, "rev-parse", "HEAD").strip(), branch="main")
        finally:
            shutil.rmtree(target, ignore_errors=True)

    services = build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=clone)
    with TestClient(create_app(settings, services)) as client:
        repo_id = client.post("/api/repos", json={"url": "acme/signer"}).json()["id"]
        assert wait_for_status(client, repo_id)["status"] == "ready"
        yield client, services, repo_id


def test_indexing_stores_history_and_endpoint_serves_it(app_with_history):
    client, services, repo_id = app_with_history
    assert services.histories.load(repo_id) is not None
    data = client.get(f"/api/repos/{repo_id}/history", params={"path": "pkg/signer.py", "start": 1, "end": 3}).json()
    assert data["available"] and data["complete"]
    assert data["lines"][0]["subject"] == "Sign with HMAC" and data["lines"][0]["lines"] == 2
    assert data["lines"][0]["url"].startswith("https://github.com/acme/signer/commit/")
    assert [c["subject"] for c in data["recent"]] == ["Sign with HMAC", "Add a signer"]


def test_deleting_the_repo_deletes_history(app_with_history):
    client, services, repo_id = app_with_history
    assert client.delete(f"/api/repos/{repo_id}").status_code == 204
    assert HistoryStore(services.settings.graph_dir).load(repo_id) is None


def _events(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_fast_mode_adds_history_for_why_questions(app_with_history):
    client, services, repo_id = app_with_history
    _events(client.post(f"/api/repos/{repo_id}/chat", json={"question": "Why does sign use hmac_digest?"}))
    prompt = services.generator.calls[-1]["prompt"]
    assert "## Git history" in prompt and "Sign with HMAC" in prompt
    _events(client.post(f"/api/repos/{repo_id}/chat", json={"question": "How does verify work?"}))
    assert "## Git history" not in services.generator.calls[-1]["prompt"]


def test_agent_and_mcp_history_tool(app_with_history):
    _, services, repo_id = app_with_history
    s = services
    tools = CodeTools(
        repo_id,
        s.retriever,
        s.store,
        s.knowledge.load(repo_id),
        s.graphs.load(repo_id),
        history=s.histories.load(repo_id),
    )
    text, step = tools.run("get_history", {"name": "sign"}, 1)
    assert "Sign with HMAC" in text and not step.error and step.location["path"] == "pkg/signer.py"
    text, _ = tools.run("get_history", {"path": "pkg/signer.py", "start_line": 10, "end_line": 11}, 2)
    assert "Sign with HMAC" in text  # hmac_digest was added by that commit
    assert CodeTools(repo_id, s.retriever, s.store, None, {}).run("get_history", {"name": "sign"}, 3)[1].error
    assert "Sign with HMAC" in CodeIndex(services).run("get_history", None, name="sign")


def test_history_can_be_turned_off(settings, source_repo, tmp_path):
    off = replace(settings, git_history_commits=0)

    @contextmanager
    def clone(ref, token=None, revision=None):
        target = tmp_path / "clone-off"
        shutil.copytree(source_repo, target)
        try:
            yield ClonedRepo(path=target, commit="x", branch="main")
        finally:
            shutil.rmtree(target, ignore_errors=True)

    services = build_services(off, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=clone)
    with TestClient(create_app(off, services)) as client:
        repo_id = client.post("/api/repos", json={"url": "acme/signer"}).json()["id"]
        wait_for_status(client, repo_id)
        assert services.histories.load(repo_id) is None
        assert (
            client.get(f"/api/repos/{repo_id}/history", params={"path": "pkg/signer.py"}).json()["available"] is False
        )
