import json
import shutil
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.cloning import ClonedRepo
from app.services.container import build_services
from app.services.impact import (
    InvalidDiff,
    analyze_impact,
    fetch_pull_request,
    is_test_path,
    parse_diff,
    parse_pr_url,
    render_report,
)
from tests.conftest import FakeEmbedder, FakeGenerator, wait_for_status, write_repo

REPO = {
    "shop/pricing.py": (
        "def round_cents(value):\n"  # 1
        "    return round(value, 2)\n"  # 2
        "\n"  # 3
        "\n"  # 4
        "def apply_discount(price, percent):\n"  # 5
        "    cut = price * percent / 100\n"  # 6
        "    return round_cents(price - cut)\n"  # 7
    ),
    "shop/cart.py": (
        "from shop.pricing import apply_discount\n"  # 1
        "\n"  # 2
        "\n"  # 3
        "class Cart:\n"  # 4
        "    def __init__(self):\n"  # 5
        "        self.items = []\n"  # 6
        "\n"  # 7
        "    def total(self, percent=0):\n"  # 8
        "        subtotal = sum(self.items)\n"  # 9
        "        return apply_discount(subtotal, percent)\n"  # 10
    ),
    "shop/checkout.py": ("from shop.cart import Cart\n\n\ndef checkout(cart):\n    return {'due': cart.total(10)}\n"),
    "tests/test_pricing.py": (
        "from shop.pricing import apply_discount\n\n\ndef test_discount():\n    assert apply_discount(100, 10) == 90\n"
    ),
    "shop/unused.py": "def lonely():\n    return 1\n",
}

DIFF = """diff --git a/shop/pricing.py b/shop/pricing.py
index 1111111..2222222 100644
--- a/shop/pricing.py
+++ b/shop/pricing.py
@@ -1,2 +1,2 @@
 def round_cents(value):
-    return round(value, 2)
+    return round(value + 1e-9, 2)
"""


@pytest.fixture
def shop_services(settings, tmp_path):
    source = write_repo(tmp_path / "shop-src", REPO)

    @contextmanager
    def clone(ref, token=None, revision=None):
        target = tmp_path / "shop-clone"
        shutil.copytree(source, target)
        try:
            yield ClonedRepo(path=target, commit="base123", branch="main")
        finally:
            shutil.rmtree(target, ignore_errors=True)

    return build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator(), clone=clone)


@pytest.fixture
def shop(settings, shop_services):
    with TestClient(create_app(settings, shop_services)) as client:
        repo_id = client.post("/api/repos", json={"url": "acme/shop"}).json()["id"]
        assert wait_for_status(client, repo_id)["status"] == "ready"
        yield client, shop_services, repo_id


# --- diff parsing ------------------------------------------------------------


def test_parse_git_diff_keeps_old_side_line_numbers():
    [change] = parse_diff(DIFF)
    assert change.path == "shop/pricing.py" and change.old_path == "shop/pricing.py"
    assert change.status == "modified"
    assert change.removed_lines == [2]
    assert change.insertions == [(3, True)]
    assert (change.added, change.removed) == (1, 1)


def test_parse_added_deleted_and_renamed_files():
    diff = """diff --git a/new.py b/new.py
new file mode 100644
--- /dev/null
+++ b/new.py
@@ -0,0 +1,2 @@
+def fresh():
+    return 1
diff --git a/old.py b/old.py
deleted file mode 100644
--- a/old.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def gone():
-    return 0
diff --git a/a.py b/b.py
similarity index 90%
rename from a.py
rename to b.py
"""
    changes = {c.path: c for c in parse_diff(diff)}
    assert changes["new.py"].status == "added" and changes["new.py"].old_path is None
    assert changes["old.py"].status == "deleted" and changes["old.py"].removed_lines == [1, 2]
    assert changes["b.py"].status == "renamed" and changes["b.py"].old_path == "a.py"


def test_plain_multi_file_diff_without_git_headers():
    diff = """--- a/x.py
+++ b/x.py
@@ -1,2 +1,2 @@
-a = 1
+a = 2
 b = 1
--- a/y.py
+++ b/y.py
@@ -4 +4 @@
-c = 1
+c = 3
"""
    changes = parse_diff(diff)
    assert [c.path for c in changes] == ["x.py", "y.py"]
    assert changes[0].removed_lines == [1] and changes[1].removed_lines == [4]


def test_rejects_text_that_is_not_a_diff():
    with pytest.raises(InvalidDiff):
        parse_diff("hello world")


def test_pr_url_parsing_is_strict():
    pr = parse_pr_url("https://github.com/acme/shop/pull/42/files")
    assert (pr.full_name, pr.number) == ("acme/shop", 42)
    for bad in ("https://gitlab.com/a/b/pull/1", "file:///etc/passwd", "https://github.com/a/b/issues/3"):
        with pytest.raises(InvalidDiff):
            parse_pr_url(bad)


def test_test_paths():
    assert is_test_path("tests/test_pricing.py") and is_test_path("src/cart.test.ts") and is_test_path("pkg/x_test.go")
    assert not is_test_path("shop/pricing.py") and not is_test_path("docs/guide.md")


# --- analysis ----------------------------------------------------------------


def test_walks_callers_up_the_call_graph(shop):
    _, services, repo_id = shop
    kg, graph = services.knowledge.load(repo_id), services.graphs.load(repo_id)
    report = analyze_impact(kg, graph, parse_diff(DIFF))

    assert [c.symbol.qualname for c in report.changed] == ["round_cents"]
    assert report.changed[0].lines_changed == 1  # one edited line, not a removal plus an addition
    depth = {i.symbol.qualname: i.depth for i in report.impacted}
    assert depth["apply_discount"] == 1
    assert depth["Cart.total"] == 2
    assert depth["test_discount"] == 2
    assert depth.get("checkout") == 3
    assert "lonely" not in depth
    assert report.tests == ["tests/test_pricing.py"]
    text = render_report(report)
    assert "round_cents" in text and "depth 1: apply_discount" in text


def test_depth_limit(shop):
    _, services, repo_id = shop
    kg, graph = services.knowledge.load(repo_id), services.graphs.load(repo_id)
    report = analyze_impact(kg, graph, parse_diff(DIFF), max_depth=1)
    assert {i.symbol.qualname for i in report.impacted} == {"apply_discount"}


def test_indented_insertion_belongs_to_the_function_above(shop):
    _, services, repo_id = shop
    diff = """--- a/shop/cart.py
+++ b/shop/cart.py
@@ -9,2 +9,3 @@
         subtotal = sum(self.items)
         return apply_discount(subtotal, percent)
+        # unreachable note
"""
    report = analyze_impact(services.knowledge.load(repo_id), services.graphs.load(repo_id), parse_diff(diff))
    assert [c.symbol.qualname for c in report.changed] == ["Cart.total"]


def test_deleting_a_called_file_is_high_risk(shop):
    _, services, repo_id = shop
    diff = """diff --git a/shop/pricing.py b/shop/pricing.py
deleted file mode 100644
--- a/shop/pricing.py
+++ /dev/null
@@ -1,7 +0,0 @@
-def round_cents(value):
-    return round(value, 2)
-
-
-def apply_discount(price, percent):
-    cut = price * percent / 100
-    return round_cents(price - cut)
"""
    report = analyze_impact(services.knowledge.load(repo_id), services.graphs.load(repo_id), parse_diff(diff))
    assert {c.symbol.qualname for c in report.changed} == {"round_cents", "apply_discount"}
    assert all(c.removed for c in report.changed)
    assert "shop/cart.py" in report.dependent_files
    assert any("still called" in r for r in report.risk_reasons)


def test_unindexed_and_new_files(shop):
    _, services, repo_id = shop
    diff = """diff --git a/shop/new.py b/shop/new.py
new file mode 100644
--- /dev/null
+++ b/shop/new.py
@@ -0,0 +1 @@
+x = 1
"""
    report = analyze_impact(services.knowledge.load(repo_id), services.graphs.load(repo_id), parse_diff(diff))
    assert not report.changed and not report.impacted
    assert report.files[0].indexed is False
    assert report.risk == "low"


# --- API ---------------------------------------------------------------------


def _events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_impact_endpoint_streams_report_then_explanation(shop):
    client, services, repo_id = shop
    response = client.post(f"/api/repos/{repo_id}/impact", json={"diff": DIFF, "explain": True})
    assert response.status_code == 200
    events = _events(response)
    assert events[0]["type"] == "impact"
    report = events[0]["report"]
    assert report["changed"][0]["qualname"] == "round_cents"
    assert {i["qualname"] for i in report["impacted"]} >= {"apply_discount", "Cart.total"}
    assert any(e["type"] == "token" for e in events)
    assert events[-1]["type"] == "done"
    prompt = services.generator.calls[-1]["prompt"]
    assert "round_cents" in prompt and "apply_discount" in prompt and "```diff" in prompt


def test_impact_endpoint_without_explanation(shop):
    client, services, repo_id = shop
    calls_before = len(services.generator.calls)
    events = _events(client.post(f"/api/repos/{repo_id}/impact", json={"diff": DIFF}))
    assert [e["type"] for e in events] == ["impact", "done"]
    assert len(services.generator.calls) == calls_before


def test_impact_endpoint_validates_input(shop):
    client, _, repo_id = shop
    assert client.post(f"/api/repos/{repo_id}/impact", json={}).status_code == 422
    assert client.post(f"/api/repos/{repo_id}/impact", json={"diff": "nope"}).status_code == 422
    assert (
        client.post(f"/api/repos/{repo_id}/impact", json={"pr_url": "https://github.com/other/repo/pull/1"}).status_code
        == 422
    )
    assert client.post("/api/repos/missing/impact", json={"diff": DIFF}).status_code == 404


def test_fetch_pull_request_uses_the_github_api():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.headers.get("accept"), request.headers.get("authorization")))
        if request.headers["accept"] == "application/vnd.github.diff":
            return httpx.Response(200, text=DIFF)
        return httpx.Response(
            200, json={"title": "Fix rounding", "base": {"sha": "base123"}, "head": {"sha": "head456"}}
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        pr, diff = fetch_pull_request("https://github.com/acme/shop/pull/7", token="tkn", client=client)
    assert (pr.title, pr.base_sha, pr.number) == ("Fix rounding", "base123", 7)
    assert diff == DIFF
    assert seen[0] == ("/repos/acme/shop/pulls/7", "application/vnd.github+json", "Bearer tkn")


def test_fetch_pull_request_not_found():
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))) as client:
        with pytest.raises(InvalidDiff, match="GITHUB_TOKEN"):
            fetch_pull_request("https://github.com/acme/shop/pull/7", client=client)
