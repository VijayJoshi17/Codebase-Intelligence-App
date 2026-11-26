"""Syntax outlines (tree-sitter + Python ast) and the chunks and graph built from them."""

import pytest

from app.services import syntax
from app.services.chunking import chunk_file
from app.services.knowledge_graph import build_knowledge_graph
from app.services.scanner import SourceFile
from app.services.syntax import outline


def _needs(lang: str) -> None:
    if syntax._parser(lang) is None:
        pytest.skip(f"tree-sitter grammar for {lang} is not available (offline?)")


def _flat(defs):
    return {d.qualname: d for top in defs for d in top.walk()}


SAMPLES = {
    # path: (source, expected {qualname: kind}, a (caller, callee) pair)
    "svc.go": (
        "package main\n\n// Server serves.\ntype Server struct{ n int }\n\n"
        "func (s *Server) Run() error {\n\treturn helper(s.n)\n}\n\n"
        'func helper(n int) error { return fmt.Errorf("x") }\n',
        {"Server": "class", "Server.Run": "method", "helper": "function"},
        ("Server.Run", "helper"),
    ),
    "lib.rs": (
        "/// A thing.\npub struct Thing;\n\nimpl Thing {\n    pub fn go(&self) -> u8 { helper() }\n}\n\n"
        "fn helper() -> u8 { 1 }\n",
        {"Thing": "class", "Thing.go": "method", "helper": "function"},
        ("Thing.go", "helper"),
    ),
    "Svc.java": (
        "public class Svc {\n  /** Runs. */\n  public void run() { helper(); }\n  private int helper() { return 1; }\n}\n",
        {"Svc": "class", "Svc.run": "method", "Svc.helper": "method"},
        ("Svc.run", "Svc.helper"),
    ),
    "svc.rb": (
        "class Svc\n  def run\n    helper(1)\n  end\n\n  def helper(x)\n    x\n  end\nend\n",
        {"Svc": "class", "Svc.run": "method", "Svc.helper": "method"},
        ("Svc.run", "Svc.helper"),
    ),
    "Svc.cs": (
        "namespace N {\n  public class Svc {\n    public void Run() { Helper(); }\n    int Helper() { return 1; }\n  }\n}\n",
        {"Svc": "class", "Svc.Run": "method", "Svc.Helper": "method"},
        ("Svc.Run", "Svc.Helper"),
    ),
    "Svc.kt": (
        "class Svc {\n    fun run() { helper() }\n    private fun helper() = 1\n}\n\nfun top() = Svc().run()\n",
        {"Svc": "class", "Svc.run": "method", "Svc.helper": "method", "top": "function"},
        ("Svc.run", "Svc.helper"),
    ),
    "svc.cpp": (
        "class Svc {\n public:\n  void run() { helper(); }\n private:\n  int helper();\n};\n\n"
        "int Svc::helper() { return 1; }\n",
        {"Svc": "class", "Svc.run": "method", "Svc.helper": "method"},
        ("Svc.run", "Svc.helper"),
    ),
    "app.ts": (
        'import { api } from "./api";\n\n/** Greets people. */\nexport class Greeter {\n'
        "  greet(times: number): string {\n    return helper(String(times));\n  }\n}\n\n"
        "export const arrow = async (x: number) => helper(String(x));\n\n"
        "function helper(n: string) { return api.format(n); }\n",
        {"Greeter": "class", "Greeter.greet": "method", "arrow": "function", "helper": "function"},
        ("Greeter.greet", "helper"),
    ),
}


@pytest.mark.parametrize("path", list(SAMPLES))
def test_outline_finds_definitions_methods_and_calls(path):
    source, expected, (caller, callee) = SAMPLES[path]
    _needs(syntax.tree_sitter_language(path))
    defs = outline(path, "", source)
    found = _flat(defs)
    assert {q: d.kind for q, d in found.items() if q in expected} == expected
    assert callee.rsplit(".", 1)[-1] in found[caller].calls
    for d in found.values():
        assert 1 <= d.start_line <= d.end_line <= source.count("\n") + 1


def test_definitions_include_leading_doc_comments_and_signatures():
    _needs("typescript")
    source = SAMPLES["app.ts"][0]
    found = _flat(outline("app.ts", "typescript", source))
    lines = source.splitlines()
    assert lines[found["Greeter"].start_line - 1] == "/** Greets people. */"
    assert found["Greeter"].signature == "class Greeter"
    assert found["Greeter.greet"].signature == "greet(times: number): string"
    assert found["arrow"].signature.startswith("arrow = async (x: number) =>")


def test_python_outline_uses_ast_without_tree_sitter():
    source = "@cache\ndef f(x):\n    return g(x)\n\n\nclass C(Base):\n    def m(self):\n        return f(1)\n"
    found = _flat(outline("m.py", "python", source))
    assert found["f"].start_line == 1 and found["f"].calls == ["g"]
    assert found["C.m"].kind == "method" and found["C"].signature == "class C(Base):"


def test_large_class_methods_carry_class_context():
    _needs("java")
    methods = "\n".join(f"  public int m{i}(int x) {{\n    return x + {i} * compute(x, {i});\n  }}" for i in range(12))
    file = SourceFile("Big.java", f"public class Big extends Base {{\n{methods}\n}}\n", "java")
    chunks = chunk_file(file, max_chars=400)
    method_chunks = [c for c in chunks if c.kind == "method"]
    assert {c.symbol for c in method_chunks} == {f"Big.m{i}" for i in range(12)}
    assert all(c.context.startswith("public class Big extends Base › public int m") for c in method_chunks)
    assert "In: public class Big extends Base" in method_chunks[0].embedding_text()


def test_tiny_neighbouring_definitions_are_merged():
    _needs("javascript")
    getters = "\n".join(f"export const get{i} = () => {i};" for i in range(10))
    file = SourceFile("getters.js", getters + "\n", "javascript")
    chunks = chunk_file(file, max_chars=1500)
    assert len(chunks) < 10  # merged, not ten two-word chunks
    assert sum(c.end_line - c.start_line + 1 for c in chunks) == 10


def test_knowledge_graph_links_calls_across_languages():
    _needs("go")
    source = SAMPLES["svc.go"][0]
    file = SourceFile("svc.go", source, "go")
    kg = build_knowledge_graph([file], chunk_file(file), {})
    assert ("svc.go::Server.Run", "svc.go::helper") in kg.calls
    assert kg.find("Run")[0].qualname == "Server.Run"


def test_falls_back_to_line_patterns_without_a_grammar(monkeypatch):
    monkeypatch.setattr(syntax, "_parser", lambda lang: None)
    padding = "  // long enough that the fallback keeps each definition in its own chunk\n" * 12
    source = (
        "export function add(a, b) {\n" + padding + "  return a + b;\n}\n\n"
        "export class Service {\n" + padding + "  run() { return add(1, 2); }\n}\n"
    )
    file = SourceFile("x.ts", source, "typescript")
    chunks = chunk_file(file)
    assert {"add", "Service"} <= {c.symbol for c in chunks}
    kg = build_knowledge_graph([file], chunks, {})
    assert {s.name for s in kg.symbols.values()} >= {"add", "Service"}


def test_non_code_files_are_not_parsed():
    assert syntax.tree_sitter_language("config.yaml") is None
    assert syntax.tree_sitter_language("README.md") is None
    assert outline("data.json", "json", "{}") is None


def test_helpers_inside_test_callbacks_are_not_definitions():
    _needs("typescript")
    source = (
        "import test from 'ava';\n\n"
        "const sharedHelper = (x: number) => x + 1;\n\n"
        "test('retries', async t => {\n"
        "  const fetch = async () => new Response('ok');\n"
        "  function local() { return fetch(); }\n"
        "  t.is(await local(), sharedHelper(1));\n"
        "});\n\n"
        "export type Options = {\n  retry?: number;\n};\n"
    )
    found = _flat(outline("test/retry.ts", "typescript", source))
    assert set(found) == {"sharedHelper", "Options"}
    chunks = chunk_file(SourceFile("test/retry.ts", source, "typescript"))
    test_chunk = next(c for c in chunks if "test('retries'" in c.text)
    assert "function local()" in test_chunk.text  # the whole test stays together


def test_private_js_members_keep_their_signature():
    _needs("typescript")
    source = "class Ky {\n  // budget left\n  #remaining(): number {\n    return 1;\n  }\n}\n"
    found = _flat(outline("Ky.ts", "typescript", source))
    assert found["Ky.#remaining"].signature == "#remaining(): number"
