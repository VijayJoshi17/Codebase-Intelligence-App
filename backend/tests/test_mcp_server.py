import asyncio
import os
import sys
from pathlib import Path

import pytest
from mcp import Client, StdioServerParameters

from app.mcp_server import CodeIndex, RepoLookupError, build_server
from app.services.container import build_services
from tests.conftest import FakeEmbedder, FakeGenerator, wait_for_status
from tests.test_impact import DIFF, shop, shop_services  # noqa: F401  (pytest fixtures)

BACKEND = Path(__file__).resolve().parents[1]


def _text(result) -> str:
    return "\n".join(block.text for block in result.content if getattr(block, "type", "") == "text")


def test_code_index_resolves_repositories(shop):  # noqa: F811
    _, services, repo_id = shop
    index = CodeIndex(services)
    assert index.resolve(None).id == repo_id  # the only ready repo is the default
    for name in ("acme/shop", "ACME/Shop", "https://github.com/acme/shop", "shop", repo_id):
        assert index.resolve(name).id == repo_id
    with pytest.raises(RepoLookupError, match="acme/shop"):
        index.resolve("someone/else")
    assert "acme/shop" in index.list_repos()


def test_code_index_tools(shop):  # noqa: F811
    _, services, _ = shop
    index = CodeIndex(services)
    assert "shop/pricing.py" in index.run("find_symbol", None, name="apply_discount")
    assert "Cart.total" in index.run("get_callers", None, name="apply_discount")
    assert "round_cents" in index.run("get_callees", None, name="apply_discount")
    assert "return round(value, 2)" in index.run("read_symbol", None, name="round_cents")
    assert "shop/cart.py" in index.run("list_files", None, folder="shop")
    assert "pricing" in index.run("search_code", None, query="discount price percent")
    report = index.analyze_impact(None, diff=DIFF)
    assert "depth 1: apply_discount" in report and "tests/test_pricing.py" in report


def test_code_index_sees_repos_indexed_after_it_started(shop, settings):  # noqa: F811
    """The MCP server is a separate process: it must pick up what the web app indexes later."""
    client, _, _ = shop
    index = CodeIndex(build_services(settings, embedder=FakeEmbedder(), generator=FakeGenerator()))
    assert index.list_repos().count("\n- ") == 1
    second = client.post("/api/repos", json={"url": "acme/shop2"}).json()["id"]
    wait_for_status(client, second)
    assert index.list_repos().count("\n- ") == 2
    assert index.resolve("acme/shop2").id == second
    with pytest.raises(RepoLookupError, match="Several repositories"):
        index.resolve(None)


def test_mcp_protocol_in_process(shop):  # noqa: F811
    _, services, _ = shop
    server = build_server(CodeIndex(services))

    async def go():
        async with Client(server) as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            assert set(tools) == {
                "list_repos",
                "search_code",
                "find_symbol",
                "read_symbol",
                "read_code",
                "get_callers",
                "get_callees",
                "repo_map",
                "list_modules",
                "list_files",
                "analyze_impact",
                "onboarding_tour",
                "code_history",
            }
            assert tools["get_callers"].annotations.read_only_hint is True
            callers = await client.call_tool("get_callers", {"name": "round_cents", "repo": "acme/shop"})
            assert "apply_discount" in _text(callers) and not callers.is_error
            impact = await client.call_tool("analyze_impact", {"diff": DIFF})
            assert "Cart.total" in _text(impact)
            missing = await client.call_tool("repo_map", {"repo": "nobody/nothing"})
            assert missing.is_error and "isn't indexed" in _text(missing)

    asyncio.run(go())


def test_mcp_server_over_stdio(shop, settings):  # noqa: F811
    """Launch the real entry point: stdout must carry nothing but the protocol."""
    env = {**os.environ, "DATA_DIR": str(settings.data_dir), "LLM_PROVIDER": "auto", "PYTHONPATH": str(BACKEND)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "app.mcp_server"], env=env, cwd=str(BACKEND))

    async def go():
        async with Client(params) as client:
            listed = _text(await client.call_tool("list_repos", {}))
            assert "acme/shop" in listed
            symbol = _text(await client.call_tool("find_symbol", {"name": "Cart"}))
            assert "shop/cart.py" in symbol

    asyncio.run(asyncio.wait_for(go(), timeout=60))
