import json

from app.mcp_server import CodeIndex
from app.services.tour import GuideCache, _layers, build_tour, render_tour
from tests.test_impact import shop, shop_services  # noqa: F401  (pytest fixtures)


def test_layers_put_foundations_first_and_survive_cycles():
    # 2 -> 1 -> 0 (2 uses 1 uses 0), and a cycle 3 <-> 4 on top of 0
    edges = {(2, 1): 3.0, (1, 0): 1.0, (3, 4): 1.0, (4, 3): 1.0, (4, 0): 1.0}
    layers = _layers([0, 1, 2, 3, 4], edges)
    assert layers[0] == 0 and layers[1] == 1 and layers[2] == 2
    assert layers[3] >= 1 and layers[4] >= 1  # the cycle is broken, not looped forever


def test_key_symbols_prefer_public_classes_and_functions():
    from app.services.knowledge_graph import Symbol
    from app.services.tour import _key_symbols

    def sym(name, kind, rank):
        return Symbol(f"a.py::{name}", name, name, kind, "a.py", 1, 2, rank=rank)

    symbols = [
        sym("T", "constant", 0.9),
        sym("_helper", "function", 0.8),
        sym("run", "function", 0.1),
        sym("App", "class", 0.2),
        sym("current_app", "constant", 0.5),
    ]
    # No type variable or private helper while public code exists.
    assert [s.name for s in _key_symbols(symbols, 4)] == ["current_app", "App", "run"]
    assert [s.name for s in _key_symbols([sym("_only", "function", 0.1)], 4)] == ["_only"]


def test_build_tour_orders_reading_and_links_modules(shop):  # noqa: F811
    _, services, repo_id = shop
    kg, graph = services.knowledge.load(repo_id), services.graphs.load(repo_id)
    tour = build_tour(kg, graph)

    paths = [s.path for s in tour.stops]
    assert paths and not any(p.startswith("tests/") for p in paths)
    assert set(paths) <= set(graph)
    pricing = next(s for s in tour.stops if s.path == "shop/pricing.py")
    assert {s.qualname for s in pricing.symbols} >= {"apply_discount"}
    assert "Imported by" in pricing.reason

    ids = {m.community.id for m in tour.modules}
    assert all(a in ids and b in ids and a != b for a, b, _ in tour.edges)
    cart_module = kg.file_community["shop/cart.py"]
    pricing_module = kg.file_community["shop/pricing.py"]
    if cart_module != pricing_module:
        assert (cart_module, pricing_module) in {(a, b) for a, b, _ in tour.edges}
    data = tour.to_dict()
    assert json.dumps(data)  # serialisable
    assert "Read these first" in render_tour(tour)


def test_tour_endpoint(shop):  # noqa: F811
    client, _, repo_id = shop
    data = client.get(f"/api/repos/{repo_id}/tour").json()
    assert data["stops"] and data["modules"]
    assert data["guide"] is None
    assert client.get("/api/repos/missing/tour").status_code == 404


def _events(response):
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_guide_is_written_once_per_commit(shop):  # noqa: F811
    client, services, repo_id = shop
    first = _events(client.post(f"/api/repos/{repo_id}/tour/guide", json={}))
    assert first[-1]["type"] == "done"
    text = "".join(e["text"] for e in first if e["type"] == "token")
    prompt = services.generator.calls[-1]["prompt"]
    assert "Read these first" in prompt and "shop/pricing.py" in prompt
    calls = len(services.generator.calls)

    again = _events(client.post(f"/api/repos/{repo_id}/tour/guide", json={}))
    assert "".join(e["text"] for e in again if e["type"] == "token") == text.strip()
    assert len(services.generator.calls) == calls  # served from the cache
    assert client.get(f"/api/repos/{repo_id}/tour").json()["guide"] == text.strip()

    _events(client.post(f"/api/repos/{repo_id}/tour/guide", json={"refresh": True}))
    assert len(services.generator.calls) == calls + 1


def test_guide_cache_is_per_commit_and_deleted_with_the_repo(shop, tmp_path):  # noqa: F811
    cache = GuideCache(tmp_path)
    cache.put("r", "abc", "Guide")
    assert cache.get("r", "abc") == "Guide" and cache.get("r", "def") is None

    client, services, repo_id = shop
    _events(client.post(f"/api/repos/{repo_id}/tour/guide", json={}))
    assert GuideCache(services.settings.graph_dir).get(repo_id, "base123")
    assert client.delete(f"/api/repos/{repo_id}").status_code == 204
    assert GuideCache(services.settings.graph_dir).get(repo_id, "base123") is None


def test_mcp_tour(shop):  # noqa: F811
    _, services, _ = shop
    text = CodeIndex(services).tour(None)
    assert text.startswith("Guided tour of acme/shop") and "shop/pricing.py" in text
