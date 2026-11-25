from app.services.chunking import chunk_file, chunk_files
from app.services.scanner import SourceFile


def _src(path, content, language):
    return SourceFile(path=path, content=content, language=language)


def _assert_line_ranges_match(file: SourceFile, chunks):
    lines = file.content.splitlines()
    for chunk in chunks:
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line]), chunk.id


PY = """import os

CONSTANT = 1


@decorator
def first(a):
    return a


class Small:
    x = 1

    def method(self):
        return 2


if __name__ == "__main__":
    first(1)
"""


def test_python_chunks_cover_functions_classes_and_module_code():
    file = _src("m.py", PY, "python")
    chunks = chunk_file(file)
    _assert_line_ranges_match(file, chunks)

    by_symbol = {c.symbol: c for c in chunks if c.symbol}
    assert by_symbol["first"].kind == "function"
    assert by_symbol["first"].text.startswith("@decorator")  # decorators are included
    assert by_symbol["Small"].kind == "class"
    module = [c for c in chunks if c.kind == "module"]
    assert any("import os" in c.text for c in module)
    assert any("__main__" in c.text for c in module)


def test_large_python_class_is_split_by_method():
    methods = "\n".join(f"    def m{i}(self):\n" + "        x = 1\n" * 20 for i in range(10))
    content = f'class Big:\n    """Doc."""\n    attr = 1\n\n{methods}\n'
    file = _src("big.py", content, "python")
    chunks = chunk_file(file, max_chars=600)
    _assert_line_ranges_match(file, chunks)
    assert {c.symbol for c in chunks if c.kind == "method"} == {f"Big.m{i}" for i in range(10)}
    assert all(len(c.text) <= 600 for c in chunks)


def test_long_function_is_split_into_windows():
    content = "def long():\n" + "".join(f"    x{i} = {i}\n" for i in range(400))
    file = _src("long.py", content, "python")
    chunks = chunk_file(file, max_chars=500)
    _assert_line_ranges_match(file, chunks)
    assert len(chunks) > 5
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 401


def test_invalid_python_falls_back_to_plain_chunks():
    file = _src("bad.py", "def broken(:\n    pass\n", "python")
    chunks = chunk_file(file)
    assert len(chunks) == 1 and chunks[0].kind == "code"


def test_typescript_boundaries_and_comments():
    content = (
        "import x from 'y';\n\n"
        "// Adds numbers\n"
        "export function add(a: number, b: number) {\n  return a + b;\n}\n\n"
        "export const handler = async (req) => {\n  return req;\n};\n\n"
        "export class Service {\n  run() {}\n}\n"
    )
    file = _src("a.ts", content, "typescript")
    chunks = chunk_file(file, max_chars=60)
    _assert_line_ranges_match(file, chunks)
    symbols = {c.symbol for c in chunks}
    assert {"add", "handler", "Service"} <= symbols
    add = next(c for c in chunks if c.symbol == "add")
    assert add.text.startswith("// Adds numbers")


def test_markdown_split_on_headings():
    content = "# Title\n\nIntro\n\n## Install\n\npip install\n\n```\n# not a heading\n```\n\n## Use\n\nrun\n"
    file = _src("README.md", content, "markdown")
    chunks = chunk_file(file, max_chars=200)
    _assert_line_ranges_match(file, chunks)
    assert [c.symbol for c in chunks] == ["Title", "Install", "Use"]


def test_chunk_ids_are_unique():
    files = [_src("m.py", PY, "python"), _src("README.md", "# a\n\nb\n", "markdown")]
    chunks = chunk_files(files)
    assert len({c.id for c in chunks}) == len(chunks)
