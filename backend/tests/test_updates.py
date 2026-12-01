import hashlib
import hmac
import json
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.cloning import ClonedRepo
from app.services.container import build_services
from app.services.repo_url import parse_repo_url
from app.services.updates import Updater, remote_head, valid_signature
from tests.conftest import FakeEmbedder, FakeGenerator, wait_for_status

OLD, NEW = "a" * 40, "b" * 40
SECRET = "s3cret"


class Remote:
    """Stands in for GitHub: the branch's head commit, and a clone that can be held mid-index."""

    def __init__(self, sample_repo, tmp_path):
        self.sample_repo, self.tmp_path = sample_repo, tmp_path
        self.commit = OLD
        self.hold = threading.Event()
        self.hold.set()
        self.clones = 0
        self.head_calls = 0

    @contextmanager
    def clone(self, ref, token=None, revision=None):
        self.clones += 1
        self.hold.wait(10)
        target = self.tmp_path / f"clone-{self.clones}"
        shutil.copytree(self.sample_repo, target)
        try:
            yield ClonedRepo(path=target, commit=self.commit, branch="main")
        finally:
            shutil.rmtree(target, ignore_errors=True)

    def head(self, ref, branch, token):
        self.head_calls += 1
        return self.commit


@pytest.fixture
def remote(sample_repo, tmp_path):
    return Remote(sample_repo, tmp_path)


@pytest.fixture
def app(settings, remote):
    settings = replace(settings, github_webhook_secret=SECRET)
    services = build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=remote.clone)
    services.updater.head = remote.head
    with TestClient(create_app(settings, services)) as client:
        repo_id = client.post("/api/repos", json={"url": "acme/sample"}).json()["id"]
        assert wait_for_status(client, repo_id)["status"] == "ready"
        yield client, services, repo_id


def wait_for_commit(client, repo_id, commit, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/repos/{repo_id}").json()
        if data["commit"] == commit and data["status"] == "ready":
            return data
        time.sleep(0.05)
    raise AssertionError(f"never reached {commit}")


def signed(payload: dict, event="push", secret=SECRET):
    body = json.dumps(payload).encode()
    sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return {
        "content": body,
        "headers": {"X-GitHub-Event": event, "X-Hub-Signature-256": sig, "Content-Type": "application/json"},
    }


def push(full_name="acme/sample", ref="refs/heads/main", after=NEW):
    return {"ref": ref, "after": after, "repository": {"full_name": full_name}}


# --- polling ---------------------------------------------------------------------


def test_check_up_to_date_records_the_time(app, remote):
    client, services, repo_id = app
    result = services.updater.check(services.registry.get(repo_id))
    assert result.reason == "up-to-date" and not result.updating
    assert client.get(f"/api/repos/{repo_id}").json()["last_checked_at"]
    assert remote.clones == 1


def test_new_commit_triggers_reindex(app, remote):
    client, services, repo_id = app
    remote.commit = NEW
    assert [r.reason for r in services.updater.check_all()] == ["updated"]
    data = wait_for_commit(client, repo_id, NEW)
    assert remote.clones == 2
    assert data["auto_update"] is True and data["indexed_at"]


def test_repo_keeps_answering_while_it_updates(app, remote):
    client, services, repo_id = app
    remote.commit = NEW
    remote.hold.clear()  # the clone blocks: the update is in progress
    services.updater.check(services.registry.get(repo_id))
    data = client.get(f"/api/repos/{repo_id}").json()
    assert data["status"] in ("queued", "cloning") and data["updating"] is True
    assert data["commit"] == OLD  # still describes the index that is answering
    assert data["file_count"] > 0
    assert client.get(f"/api/repos/{repo_id}/tour").status_code == 200
    response = client.post(f"/api/repos/{repo_id}/chat", json={"question": "How is the user authenticated?"})
    assert response.status_code == 200 and '"type": "done"' in response.text
    remote.hold.set()
    assert wait_for_commit(client, repo_id, NEW)["updating"] is False


def test_first_index_still_blocks_until_ready(settings, remote):
    remote.hold.clear()
    services = build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=remote.clone)
    with TestClient(create_app(settings, services)) as client:
        repo_id = client.post("/api/repos", json={"url": "acme/sample"}).json()["id"]
        assert client.post(f"/api/repos/{repo_id}/chat", json={"question": "hi"}).status_code == 409
        remote.hold.set()
        wait_for_status(client, repo_id)


def test_toggle_and_check_now(app, remote):
    client, services, repo_id = app
    assert client.patch(f"/api/repos/{repo_id}", json={"auto_update": False}).json()["auto_update"] is False
    remote.commit = NEW
    assert services.updater.check_all() == []  # polling skips it
    assert remote.head_calls == 0
    result = client.post(f"/api/repos/{repo_id}/check").json()  # "check now" ignores the toggle
    assert result["reason"] == "updated"
    data = wait_for_commit(client, repo_id, NEW)
    assert data["auto_update"] is False  # the setting survives re-indexing


def test_polling_loop_runs_and_stops(app, remote):
    _, services, _ = app
    updater = Updater(services.settings, services.registry, services.indexer, head=remote.head)
    thread = threading.Thread(target=updater._loop, args=(0.02,))
    thread.start()
    deadline = time.monotonic() + 5
    while remote.head_calls < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    updater.stop()
    thread.join(2)
    assert remote.head_calls >= 2 and not thread.is_alive()


def test_remote_head_parses_ls_remote(monkeypatch):
    def fake_run(cmd, **kwargs):
        assert cmd[:2] == ["git", "ls-remote"] and cmd[-1] == "refs/heads/main"
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{NEW}\trefs/heads/main\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert remote_head(parse_repo_url("acme/sample"), "main", None) == NEW

    def failing(cmd, **kwargs):
        raise subprocess.CalledProcessError(128, cmd)

    monkeypatch.setattr(subprocess, "run", failing)
    assert remote_head(parse_repo_url("acme/sample"), "main", "token") is None


# --- webhook ---------------------------------------------------------------------


def test_signature_check():
    body = b'{"a":1}'
    good = "sha256=" + hmac.new(b"k", body, hashlib.sha256).hexdigest()
    assert valid_signature("k", body, good)
    assert not valid_signature("k", body + b" ", good) and not valid_signature("k", body, None)
    assert not valid_signature("other", body, good)


def test_webhook_push_reindexes(app, remote):
    client, _, repo_id = app
    remote.commit = NEW
    response = client.post("/api/webhooks/github", **signed(push()))
    assert response.status_code == 202 and response.json()["status"] == "reindexing"
    wait_for_commit(client, repo_id, NEW)


def test_webhook_ignores_what_it_should(app, remote):
    client, _, _ = app
    assert client.post("/api/webhooks/github", **signed({}, event="ping")).json() == {"status": "ok"}
    for payload, reason in [
        (push(ref="refs/heads/feature"), "not main"),
        (push(full_name="someone/else"), "isn't indexed"),
        (push(after=OLD), "up-to-date"),
        (push(after="0" * 40), "no new commit"),
    ]:
        data = client.post("/api/webhooks/github", **signed(payload)).json()
        assert data["status"] == "ignored" and reason in data["reason"], data
    assert client.post("/api/webhooks/github", **signed({}, event="issues")).json()["status"] == "ignored"
    assert remote.clones == 1


def test_webhook_rejects_bad_signatures(app):
    client, _, _ = app
    bad = signed(push(), secret="wrong")
    assert client.post("/api/webhooks/github", **bad).status_code == 401
    unsigned = signed(push())
    del unsigned["headers"]["X-Hub-Signature-256"]
    assert client.post("/api/webhooks/github", **unsigned).status_code == 401


def test_webhook_is_off_without_a_secret(client):
    assert client.post("/api/webhooks/github", **signed(push())).status_code == 404
