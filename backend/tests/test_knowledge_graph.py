import json

import pytest

from app.services.chunking import chunk_files
from app.services.community_summaries import parse_summary, summarize_communities
from app.services.graph import build_graph
from app.services.knowledge_graph import KnowledgeGraph, build_knowledge_graph
from app.services.retrieval import is_broad_question, linked_symbols
from app.services.scanner import SourceFile, detect_language
from tests.conftest import FakeEmbedder, FakeGenerator, wait_for_status


def _files(mapping):
    return [SourceFile(path=p, content=c, language=detect_language(p.split("/")[-1])) for p, c in mapping.items()]


REPO = {
    "auth/__init__.py": "",
    "auth/tokens.py": (
        "from auth.crypto import sign_bytes\n\n\n"
        "class TokenSigner:\n"
        "    def sign(self, value):\n"
        "        return sign_bytes(self.normalise(value))\n\n"
        "    def normalise(self, value):\n"
        "        return value.strip()\n"
    ),
    "auth/crypto.py": "import hmac\n\n\ndef sign_bytes(data):\n    return hmac.new(b'k', data.encode()).hexdigest()\n",
    "web/routes.ts": "import { render } from './views';\n\nexport function handleLogin(req) {\n  return render(req);\n}\n",
    "web/views.ts": "export function render(req) {\n  return formatPage(req);\n}\n\nfunction formatPage(req) {\n  return req;\n}\n",
    "docs/guide.md": "# Guide\n\nHow to sign tokens.\n",
    "docs/faq.md": "# FAQ\n\nQuestions.\n",
}


@pytest.fixture
def kg():
    files = _files(REPO)
    return build_knowledge_graph(files, chunk_files(files), build_graph(files))


def _edges(kg):
    return {(kg.symbols[a].qualname, kg.symbols[b].qualname) for a, b in kg.calls}


def test_entities_include_functions_classes_and_methods(kg):
    names = {(s.qualname, s.kind) for s in kg.symbols.values()}
    assert {("TokenSigner", "class"), ("TokenSigner.sign", "method"), ("sign_bytes", "function")} <= names
    assert {("handleLogin", "function"), ("render", "function"), ("formatPage", "function")} <= names
    sign = next(s for s in kg.symbols.values() if s.qualname == "TokenSigner.sign")
    assert sign.chunk_id and sign.chunk_id.startswith("auth/tokens.py:")


def test_calls_resolve_within_class_across_imports_and_across_languages(kg):
    edges = _edges(kg)
    assert ("TokenSigner.sign", "TokenSigner.normalise") in edges  # self.method()
    assert ("TokenSigner.sign", "sign_bytes") in edges  # imported function
    assert ("handleLogin", "render") in edges and ("render", "formatPage") in edges
    assert not any(callee == "new" for _, callee in edges)  # hmac.new is external
    sign_bytes = kg.find("sign_bytes")[0]
    assert [kg.symbols[c].qualname for c in kg.callers(sign_bytes.id)] == ["TokenSigner.sign"]


def test_ambiguous_names_are_not_linked():
    files = _files(
        {
            "a.py": "def run():\n    pass\n",
            "b.py": "def run():\n    pass\n",
            "c.py": "def main():\n    run()\n\n\ndef unique_helper():\n    pass\n\n\ndef go():\n    unique_helper()\n",
        }
    )
    kg = build_knowledge_graph(files, chunk_files(files), build_graph(files))
    assert _edges(kg) == {("go", "unique_helper")}


def test_communities_follow_the_code_and_group_loose_files_by_folder(kg):
    by_file = kg.file_community
    assert by_file["auth/tokens.py"] == by_file["auth/crypto.py"]
    assert by_file["web/routes.ts"] == by_file["web/views.ts"]
    assert by_file["auth/tokens.py"] != by_file["web/routes.ts"]
    assert by_file["docs/guide.md"] == by_file["docs/faq.md"]
    auth = kg.communities[by_file["auth/tokens.py"]]
    assert "sign_bytes" in auth.key_symbols and auth.summary  # structural fallback summary


def test_round_trips_through_json(kg):
    again = KnowledgeGraph.from_json(json.loads(json.dumps(kg.to_json())))
    assert _edges(again) == _edges(kg)
    assert again.file_community == kg.file_community
    assert again.find("TokenSigner.sign")[0].id == kg.find("TokenSigner.sign")[0].id


def test_summaries_are_generated_embedded_and_fall_back_on_errors(kg):
    files = _files(REPO)
    summarize_communities(kg, chunk_files(files), "acme/auth", FakeGenerator(), FakeEmbedder(), limit=1)
    first, rest = kg.communities[0], kg.communities[1:]
    assert first.generated and first.title == "Authentication helpers"
    assert all(not c.generated for c in rest)  # beyond the limit: structural summary kept
    assert all(c.embedding for c in kg.communities)

    class Broken:
        def stream(self, *args):
            raise RuntimeError("model crashed")
            yield  # pragma: no cover

    kg2 = build_knowledge_graph(files, chunk_files(files), build_graph(files))
    summarize_communities(kg2, chunk_files(files), "acme/auth", Broken(), FakeEmbedder(), limit=5)
    assert not any(c.generated for c in kg2.communities) and all(c.summary for c in kg2.communities)


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("Title: Token signing\nSummary: Signs tokens.\nUses HMAC.", ("Token signing", "Signs tokens. Uses HMAC.")),
        ("**Title:** Web views.\n**Summary:** Renders pages.", ("Web views", "Renders pages.")),
        ("I think this module signs tokens.", None),
    ],
)
def test_parse_summary(reply, expected):
    assert parse_summary(reply) == expected


def test_entity_linking_and_broad_questions(kg):
    linked = {s.qualname for s in linked_symbols("Why does TokenSigner.sign call sign_bytes?", kg)}
    assert linked == {"TokenSigner.sign", "sign_bytes"}
    assert linked_symbols("how do I sign in", kg) == []  # plain words are not entities
    assert is_broad_question("What does this project do?")
    assert is_broad_question("Give me an overview of the architecture")
    assert not is_broad_question("What does sign_bytes return?")


def test_local_graph_search_adds_callees_and_named_symbols(client, services):
    repo_id = client.post("/api/repos", json={"url": "https://github.com/acme/sample"}).json()["id"]
    wait_for_status(client, repo_id)
    events = [
        json.loads(line)
        for line in client.post(
            f"/api/repos/{repo_id}/chat", json={"question": "What does slugify do?"}
        ).text.splitlines()
    ]
    sources = events[0]["sources"]
    assert any(s["path"] == "pkg/utils.py" for s in sources)
    graph_sources = [s for s in sources if s["match"] == "graph"]
    assert all(s["note"] for s in graph_sources)

    graph = client.get(f"/api/repos/{repo_id}/graph").json()
    assert graph["modules"] and graph["modules"][0]["generated"] is True
    assert all(node["module"] is not None for node in graph["nodes"])
    assert services.generator.summary_prompts  # summaries were requested from the LLM during indexing


def test_broad_questions_use_module_summaries_not_call_neighbours(client):
    repo_id = client.post("/api/repos", json={"url": "acme/sample"}).json()["id"]
    wait_for_status(client, repo_id)
    response = client.post(f"/api/repos/{repo_id}/chat", json={"question": "What does this project do?"})
    first = json.loads(response.text.splitlines()[0])
    assert not [s for s in first["sources"] if s["match"] == "graph"]
    assert first["modules"]


def test_overload_stubs_do_not_hide_the_implementation():
    code = (
        "import typing as t\n\n\n"
        "class Signer:\n"
        "    @t.overload\n"
        "    def unsign(self, value: str) -> str: ...\n\n"
        "    @t.overload\n"
        "    def unsign(self, value: bytes) -> bytes: ...\n\n"
        "    def unsign(self, value):\n"
        "        checked = self.verify(value)\n"
        "        return checked\n\n"
        "    def verify(self, value):\n"
        "        return value\n"
    )
    files = _files({"signer.py": code})
    kg = build_knowledge_graph(files, chunk_files(files), build_graph(files))
    unsign = kg.find("Signer.unsign")[0]
    assert (unsign.start_line, unsign.end_line) == (11, 13)
    assert [kg.symbols[c].qualname for c in kg.callees(unsign.id)] == ["Signer.verify"]
