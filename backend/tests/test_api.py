import json
from contextlib import contextmanager

from app.core.errors import CloneError
from tests.conftest import wait_for_status

URL = "https://github.com/acme/sample"


def _index(client):
    response = client.post("/api/repos", json={"url": URL})
    assert response.status_code == 202, response.text
    repo = wait_for_status(client, response.json()["id"])
    assert repo["status"] == "ready", repo
    return repo


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["llm_configured"] is True


def test_rejects_bad_url(client):
    response = client.post("/api/repos", json={"url": "file:///etc"})
    assert response.status_code == 422
    assert "GitHub" in response.json()["detail"]


def test_full_index_and_explore_flow(client, fake_clone):
    repo = _index(client)
    assert repo["full_name"] == "acme/sample"
    assert repo["commit"] == "abc123"
    assert repo["file_count"] == 6  # node_modules, lock file and empty __init__.py skipped
    assert repo["progress_done"] == repo["progress_total"]  # last stage (module summaries) completed
    assert repo["symbol_count"] >= 4 and repo["call_count"] >= 2 and repo["community_count"] >= 1
    assert repo["languages"]["python"] == 3  # empty __init__.py is skipped

    assert [r["id"] for r in client.get("/api/repos").json()] == [repo["id"]]

    files = {f["path"]: f for f in client.get(f"/api/repos/{repo['id']}/files").json()}
    assert "pkg/core.py" in files and "node_modules/dep/index.js" not in files

    chunks = client.get(f"/api/repos/{repo['id']}/chunks", params={"path": "pkg/core.py"}).json()
    assert any(c["symbol"] == "authenticate_user" for c in chunks)

    graph = client.get(f"/api/repos/{repo['id']}/graph").json()
    edges = {(e["source"], e["target"]) for e in graph["edges"]}
    assert ("pkg/core.py", "pkg/utils.py") in edges
    assert ("pkg/main.py", "pkg/core.py") in edges
    assert ("web/app.ts", "web/api.ts") in edges

    # Re-submitting a ready repo is a no-op (no second clone) unless forced.
    client.post("/api/repos", json={"url": URL})
    assert len(fake_clone.calls) == 1
    client.post("/api/repos", json={"url": URL, "force": True})
    wait_for_status(client, repo["id"])
    assert len(fake_clone.calls) == 2


def test_chat_streams_sources_then_tokens(client, services):
    repo = _index(client)
    response = client.post(
        f"/api/repos/{repo['id']}/chat",
        json={
            "question": "How does authenticate_user check the password?",
            "history": [
                {"role": "assistant", "content": "Hi! (dropped: history must start with the user)"},
                {"role": "user", "content": "What is this repo?"},
                {"role": "assistant", "content": "A sample project."},
            ],
        },
    )
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["type"] == "sources"
    assert events[-1] == {"type": "done"}
    assert "".join(e["text"] for e in events if e["type"] == "token").startswith("The answer")

    sources = events[0]["sources"]
    top = sources[0]
    assert top["path"] == "pkg/core.py" and top["symbol"] == "authenticate_user"
    assert top["match"] in {"hybrid", "keyword", "semantic"}
    assert top["url"].startswith("https://github.com/acme/sample/blob/abc123/pkg/core.py#L")
    assert all(-1.0 <= s["similarity"] <= 1.0 for s in sources if s["similarity"] is not None)

    call = services.generator.calls[-1]
    assert [t.role for t in call["history"]] == ["user", "assistant"]
    assert "acme/sample" in call["system"]
    assert "pkg/core.py" in call["prompt"] and "## File imports" in call["prompt"]
    assert "## Modules of this repository" in call["prompt"]
    assert "authenticate_user (pkg/core.py) calls: slugify" in call["prompt"]
    assert events[0]["modules"] and events[0]["modules"][0]["title"]


def test_chat_requires_ready_repo(client):
    assert client.post("/api/repos/nope/chat", json={"question": "hi"}).status_code == 404


def test_delete_repo(client):
    repo = _index(client)
    assert client.delete(f"/api/repos/{repo['id']}").status_code == 204
    assert client.get(f"/api/repos/{repo['id']}").status_code == 404
    assert client.get("/api/repos").json() == []


def test_clone_failure_marks_repo_failed(client, services):
    @contextmanager
    def failing_clone(ref, token=None):
        raise CloneError("Could not clone acme/sample: repository not found")
        yield  # pragma: no cover

    services.indexer.clone = failing_clone
    response = client.post("/api/repos", json={"url": URL})
    repo = wait_for_status(client, response.json()["id"])
    assert repo["status"] == "failed"
    assert "repository not found" in repo["message"]
    assert client.post(f"/api/repos/{repo['id']}/chat", json={"question": "x"}).status_code == 409


def test_interrupted_index_is_marked_failed_on_restart(settings, services):
    from app.services.registry import RepoRecord, RepoRegistry

    services.registry.upsert(RepoRecord(id="x-1", owner="a", name="b", url="u", status="embedding"))
    reloaded = RepoRegistry(settings.registry_file)
    assert reloaded.get("x-1").status == "failed"


def test_rate_limit_reaches_the_chat_as_a_readable_error(client, services, monkeypatch):
    from app.core.errors import RateLimited

    repo = _index(client)

    def limited(system, history, prompt):
        raise RateLimited("openrouter.ai is rate-limiting vendor/model:free. Try again in about 40 s.", 40)
        yield  # pragma: no cover - makes this a generator

    monkeypatch.setattr(services.generator, "stream", limited)
    response = client.post(f"/api/repos/{repo['id']}/chat", json={"question": "How does authenticate_user work?"})
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0]["type"] == "sources"  # retrieval still worked
    assert events[-1] == {
        "type": "error",
        "message": "openrouter.ai is rate-limiting vendor/model:free. Try again in about 40 s.",
    }
