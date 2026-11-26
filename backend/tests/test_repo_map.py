"""Repo map: PageRank-based file and symbol ranking, rendering, and its use in retrieval/agent."""

from dataclasses import replace

from app.services.agent import CodeTools
from app.services.chunking import chunk_files
from app.services.graph import build_graph
from app.services.knowledge_graph import KnowledgeGraph, build_knowledge_graph
from app.services.repo_map import central_files, ensure_ranked, pagerank, render_repo_map
from app.services.scanner import SourceFile
from tests.test_api import _index

PROJECT = {
    # A leaf everything imports (like exceptions): used a lot, uses nothing.
    "app/errors.py": "class AppError(Exception):\n    pass\n",
    "app/util.py": "from app.errors import AppError\n\ndef clean(x):\n    if not x:\n        raise AppError()\n    return x\n",
    # The core: uses the others and is used by the entry point.
    "app/engine.py": (
        "from app.errors import AppError\nfrom app.util import clean\n\n\n"
        "class Engine:\n"
        "    def run(self, job):\n        return self.step(clean(job))\n\n"
        "    def step(self, job):\n        if job is None:\n            raise AppError()\n        return job\n"
    ),
    "app/main.py": "from app.engine import Engine\nfrom app.errors import AppError\n\n\ndef main():\n    return Engine().run(1)\n",
    "tests/test_engine.py": "from app.engine import Engine\nfrom app.util import clean\n\n\ndef test_run():\n    assert Engine().run(clean(1))\n",
}


def _kg() -> KnowledgeGraph:
    files = [SourceFile(path, text, "python") for path, text in PROJECT.items()]
    return build_knowledge_graph(files, chunk_files(files), build_graph(files))


def test_pagerank_favours_nodes_many_point_to():
    edges = {"a": {"hub": 1.0}, "b": {"hub": 1.0}, "c": {"hub": 1.0}, "hub": {"a": 1.0}}
    rank = pagerank(["a", "b", "c", "hub"], edges)
    assert max(rank, key=rank.get) == "hub"
    assert abs(sum(rank.values()) - 1.0) < 1e-6


def test_core_and_entry_files_outrank_leaves_and_tests():
    kg = _kg()
    central = central_files(kg, 10)
    assert "tests/test_engine.py" not in central
    assert central.index("app/engine.py") < central.index("app/errors.py")
    assert central.index("app/main.py") < central.index("app/errors.py")  # entry point
    assert kg.file_rank[central[0]] == 1.0
    assert kg.symbols["app/engine.py::Engine.step"].rank > 0  # called by Engine.run


def test_render_lists_files_with_signatures_and_survives_json():
    kg = _kg()
    text = render_repo_map(kg, max_files=3)
    assert text.splitlines()[0] in {"app/engine.py", "app/main.py"}
    assert "  class Engine:" in text and "    def run(self, job):" in text
    assert "tests/" not in text

    restored = KnowledgeGraph.from_json(kg.to_json())
    assert restored.file_rank == kg.file_rank
    assert render_repo_map(restored, max_files=3) == text


def test_graphs_saved_before_the_repo_map_are_ranked_on_demand():
    kg = _kg()
    old = KnowledgeGraph.from_json({**kg.to_json(), "file_rank": {}})
    for sym in old.symbols.values():
        sym.rank = 0.0
    files = [SourceFile(path, text, "python") for path, text in PROJECT.items()]
    ensure_ranked(old, build_graph(files))
    assert old.file_rank == kg.file_rank


def test_broad_questions_get_central_files_and_the_map(client, services):
    repo = _index(client)
    # One search hit, so the (tiny) sample repo's central files aren't already among the results.
    services.retriever.settings = replace(services.retriever.settings, top_k=1, max_related_chunks=0)
    broad = services.retriever.retrieve(repo["id"], "How is this project organised?")
    assert broad.repo_map and "pkg/core.py" in broad.repo_map
    central = [r for r in broad.chunks if r.note and "most central" in r.note]
    assert central
    assert broad.chunks[1 : 1 + len(central)] == central  # right after the search hit(s)
    assert broad.chunks[0].chunk.path not in {r.chunk.path for r in central}  # no duplicate files

    specific = services.retriever.retrieve(repo["id"], "How does authenticate_user check the password?")
    assert specific.repo_map is None


def test_agent_repo_map_tool(client, services):
    repo = _index(client)
    kg = services.knowledge.load(repo["id"])
    tools = CodeTools(repo["id"], services.retriever, services.store, kg, services.graphs.load(repo["id"]))
    text, step = tools.run("repo_map", {}, 1)
    assert "pkg/core.py" in text and step.tool == "repo_map" and not step.error
