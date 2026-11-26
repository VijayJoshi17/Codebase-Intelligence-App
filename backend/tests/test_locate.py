"""Finding where things are defined: constants as symbols, "uses" edges, name boost, query expansion."""

from dataclasses import replace

import pytest

from app.services import retrieval
from app.services.chunking import chunk_file
from app.services.graph import build_graph
from app.services.knowledge_graph import build_knowledge_graph
from app.services.query_expansion import QueryExpander, parse_terms
from app.services.scanner import SourceFile
from app.services.syntax import _parser, outline
from tests.test_api import _index


def _needs_typescript():
    if _parser("typescript") is None:
        pytest.skip("tree-sitter grammar for typescript is not available (offline?)")


NORMALIZE_TS = """import {requestMethods} from './constants.js';

const retryMethods = ['get', 'put', 'head'];

const defaultRetryOptions = {
\tlimit: 2,
\tmethods: retryMethods,
\tdelay: attemptCount => 0.3 * (2 ** (attemptCount - 1)) * 1000,
\tjitter: undefined,
};

export const normalizeRetryOptions = (retry = {}) => ({...defaultRetryOptions, ...retry});
"""


def test_top_level_constants_are_definitions_kept_whole():
    _needs_typescript()
    defs = {d.qualname: d for d in outline("source/utils/normalize.ts", "typescript", NORMALIZE_TS)}
    assert defs["defaultRetryOptions"].kind == "constant"
    assert defs["defaultRetryOptions"].signature == "const defaultRetryOptions"
    assert "delay" not in defs  # an arrow function inside the object is part of it, not a function
    assert defs["normalizeRetryOptions"].kind == "function"
    assert "defaultRetryOptions" in defs["normalizeRetryOptions"].uses

    chunks = chunk_file(SourceFile("source/utils/normalize.ts", NORMALIZE_TS, "typescript"))
    whole = next(c for c in chunks if c.symbol == "defaultRetryOptions")
    assert "limit: 2" in whole.text and "jitter" in whole.text  # one chunk, not three fragments


def test_python_module_constants():
    source = 'DEFAULTS = {\n    "limit": 2,\n}\n\n\ndef limit():\n    return DEFAULTS["limit"]\n'
    defs = {d.qualname: d for d in outline("cfg.py", "python", source)}
    assert defs["DEFAULTS"].kind == "constant" and defs["DEFAULTS"].end_line == 3
    assert defs["limit"].uses == ["DEFAULTS"]


def test_constants_in_tests_stay_module_code():
    source = "const fixture = {a: 1};\n\ntest('x', () => fixture);\n"
    _needs_typescript()
    assert outline("test/retry.ts", "typescript", source) == []


def test_uses_edges_link_constants_to_the_code_that_reads_them():
    _needs_typescript()
    files = [
        SourceFile("source/utils/normalize.ts", NORMALIZE_TS, "typescript"),
        SourceFile(
            "source/core/constants.ts", "export const requestMethods = ['get', 'post'] as const;\n", "typescript"
        ),
    ]
    kg = build_knowledge_graph(files, [c for f in files for c in chunk_file(f)], build_graph(files))
    assert (
        "source/utils/normalize.ts::normalizeRetryOptions",
        "source/utils/normalize.ts::defaultRetryOptions",
    ) in kg.calls
    assert kg.symbols["source/core/constants.ts::requestMethods"].kind == "constant"


def test_symbol_names_are_boosted_in_keyword_search():
    chunk = retrieval.StoredChunk("a", "x.ts", "typescript", 1, 3, "constant", "defaultRetryOptions", "{limit: 2}")
    text = retrieval._keyword_text(chunk)
    assert text.count("defaultRetryOptions") == retrieval.SYMBOL_BOOST + 1
    heading = retrieval.StoredChunk("b", "README.md", "markdown", 1, 3, "section", "retry", "Retries...")
    assert retrieval._keyword_text(heading).count("retry") == 1  # headings aren't boosted


def test_parse_terms_keeps_identifiers_and_drops_echoed_instructions():
    reply = "<think>retry config</think> function class names e.g defaultRetryOptions DEFAULT_RETRY utils/normalize.ts retry"
    assert parse_terms(reply) == "defaultRetryOptions DEFAULT_RETRY utils/normalize.ts retry"


class FakeExpander:
    def __init__(self, terms):
        self.terms, self.calls = terms, []

    def expand(self, question, hint=""):
        self.calls.append((question, hint))
        return self.terms


def test_query_expansion_is_searched_with_the_question(client, services):
    repo = _index(client)
    question = "Which helper lowercases names?"
    expander = FakeExpander("slugify lower")
    services.retriever.expander = expander
    services.retriever.settings = replace(services.retriever.settings, expand_queries=True)
    result = services.retriever.retrieve(repo["id"], question)
    assert expander.calls == [(question, "python")]
    assert result.expansion == "slugify lower"
    assert result.chunks[0].chunk.symbol == "slugify"

    services.retriever.settings = replace(services.retriever.settings, expand_queries=False)
    assert services.retriever.retrieve(repo["id"], question).expansion is None
    assert len(expander.calls) == 1  # off: no model call


def test_expander_caches_and_survives_failures():
    class Model:
        def __init__(self):
            self.calls = 0

        def stream(self, system, history, prompt):
            self.calls += 1
            if "boom" in prompt:
                raise RuntimeError("rate limited")
            yield "parseConfig loadSettings"

    model = Model()
    expander = QueryExpander(model)
    assert expander.expand("where is config read?") == "parseConfig loadSettings"
    assert expander.expand("where is config read?") == "parseConfig loadSettings"
    assert model.calls == 1
    assert expander.expand("boom") == ""
