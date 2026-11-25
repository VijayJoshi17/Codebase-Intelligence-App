"""Splits source files into retrieval-sized chunks with accurate line ranges.

* Python: AST-based (functions, classes, methods; decorators included).
* Other code: boundary-aware splitting on declaration keywords.
* Markdown: split on headings.
* Everything else: line windows that prefer to break on blank lines.

Every chunk is at most roughly ``max_chars`` long so it fits the embedding model's input.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from app.services.scanner import SourceFile


@dataclass(frozen=True)
class Chunk:
    id: str
    path: str
    language: str
    start_line: int  # 1-based, inclusive
    end_line: int  # 1-based, inclusive
    text: str
    kind: str = "code"  # function | class | method | module | section | code
    symbol: str | None = None

    def header(self) -> str:
        label = f" ({self.kind} {self.symbol})" if self.symbol else ""
        return f"File: {self.path} · lines {self.start_line}-{self.end_line}{label}"

    def embedding_text(self) -> str:
        return f"{self.header()}\n\n{self.text}"


# ---------------------------------------------------------------------------
# Line-window splitting (shared fallback)
# ---------------------------------------------------------------------------


def _split_lines(lines: list[str], first_line: int, max_chars: int) -> list[tuple[int, int, str]]:
    """Group ``lines`` (no trailing newlines) into windows of <= max_chars.

    Returns (start_line, end_line, text) tuples. Prefers to break on a blank line in the
    back half of a window so that chunks end at natural boundaries.
    """
    windows: list[tuple[int, int, str]] = []
    start = 0
    while start < len(lines):
        size, end = 0, start
        while end < len(lines) and (size + len(lines[end]) + 1 <= max_chars or end == start):
            size += len(lines[end]) + 1
            end += 1
        if end < len(lines):
            # Look back for a blank line to break on.
            for back in range(end - 1, start + (end - start) // 2, -1):
                if not lines[back].strip():
                    end = back + 1
                    break
        w_start, w_end = _trim(lines, start, end)
        if w_start < w_end:
            text = "\n".join(lines[w_start:w_end])
            windows.append((first_line + w_start, first_line + w_end - 1, text))
        start = end
    return windows


def _trim(lines: list[str], start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) (0-based) so it doesn't begin or end with blank lines."""
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return start, end


# ---------------------------------------------------------------------------
# Python
# ---------------------------------------------------------------------------

_DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _node_span(node: ast.AST) -> tuple[int, int]:
    start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    return start, node.end_lineno or node.lineno


def _python_chunks(file: SourceFile, max_chars: int) -> list[Chunk] | None:
    try:
        tree = ast.parse(file.content)
    except (SyntaxError, ValueError):
        return None

    lines = file.content.splitlines()
    pieces: list[tuple[int, int, str, str | None]] = []  # (start, end, kind, symbol), 1-based inclusive
    covered: set[int] = set()

    def emit(start: int, end: int, kind: str, symbol: str | None) -> None:
        pieces.append((start, end, kind, symbol))
        covered.update(range(start, end + 1))

    for node in tree.body:
        if not isinstance(node, _DEF_NODES):
            continue
        start, end = _node_span(node)
        text_len = sum(len(line) + 1 for line in lines[start - 1 : end])
        is_class = isinstance(node, ast.ClassDef)

        if text_len <= max_chars or not is_class:
            emit(start, end, "class" if is_class else "function", node.name)
            continue

        # Large class: one chunk for the class "header" (signature, docstring, attributes)
        # plus one chunk per method.
        methods = [child for child in node.body if isinstance(child, _DEF_NODES)]
        cursor = start
        for method in methods:
            m_start, m_end = _node_span(method)
            if m_start > cursor:
                emit(cursor, m_start - 1, "class", node.name)
            emit(m_start, m_end, "method", f"{node.name}.{method.name}")
            cursor = m_end + 1
        if cursor <= end:
            emit(cursor, end, "class", node.name)

    # Contiguous runs of module-level code (imports, constants, `if __name__ == ...`).
    run_start = None
    for lineno in range(1, len(lines) + 2):
        inside = lineno <= len(lines) and lineno not in covered
        if inside and run_start is None:
            run_start = lineno
        elif not inside and run_start is not None:
            pieces.append((run_start, lineno - 1, "module", None))
            run_start = None

    chunks: list[Chunk] = []
    for start, end, kind, symbol in sorted(pieces):
        s0, e0 = _trim(lines, start - 1, end)
        if s0 >= e0:
            continue
        for w_start, w_end, text in _split_lines(lines[s0:e0], s0 + 1, max_chars):
            chunks.append(_make(file, w_start, w_end, text, kind, symbol))
    return chunks


# ---------------------------------------------------------------------------
# Other programming languages
# ---------------------------------------------------------------------------

_BOUNDARY_RE = re.compile(
    r"^\s{0,4}(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:(?:public|private|protected|internal|static|abstract|final|override|open|sealed)\s+)*"
    r"(?P<kw>function\*?|class|interface|type|enum|struct|trait|impl|fn|func|def|module|namespace|object"
    r"|const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)?"
)
_COMMENT_RE = re.compile(r"^\s*(?://|/\*|\*|#|@)")
_KIND_BY_KEYWORD = {
    "function": "function",
    "function*": "function",
    "fn": "function",
    "func": "function",
    "def": "function",
    "class": "class",
    "interface": "class",
    "struct": "class",
    "trait": "class",
    "impl": "class",
    "enum": "class",
    "object": "class",
    "type": "class",
}


def _code_chunks(file: SourceFile, max_chars: int) -> list[Chunk]:
    lines = file.content.splitlines()
    boundaries: list[tuple[int, str, str | None]] = []  # (0-based line, kind, symbol)
    for idx, line in enumerate(lines):
        match = _BOUNDARY_RE.match(line)
        if not match:
            continue
        keyword = match.group("kw")
        # `const x = 1` is not interesting; `const handler = (...) =>` / `= function` is.
        if keyword in {"const", "let", "var"} and not re.search(
            r"=\s*(?:async\s*)?(?:\(|function|[A-Za-z_$][\w$]*\s*=>)", line
        ):
            continue
        start = idx
        while start > 0 and _COMMENT_RE.match(lines[start - 1]) and (not boundaries or start - 1 > boundaries[-1][0]):
            start -= 1
        boundaries.append((start, _KIND_BY_KEYWORD.get(keyword, "function"), match.group("name")))

    if not boundaries:
        return _plain_chunks(file, max_chars)

    segments: list[tuple[int, int, str, str | None]] = []
    if boundaries[0][0] > 0:
        segments.append((0, boundaries[0][0], "module", None))
    for i, (start, kind, symbol) in enumerate(boundaries):
        end = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(lines)
        segments.append((start, end, kind, symbol))

    # Merge neighbouring tiny segments so we don't embed hundreds of 2-line chunks.
    merged: list[list] = []
    for start, end, kind, symbol in segments:
        size = sum(len(line) + 1 for line in lines[start:end])
        if merged and merged[-1][4] + size <= max_chars // 2:
            merged[-1][1] = end
            merged[-1][4] += size
            if merged[-1][2] == "module":
                merged[-1][2], merged[-1][3] = kind, symbol
            else:
                merged[-1][3] = None  # several symbols -> no single name
        else:
            merged.append([start, end, kind, symbol, size])

    chunks: list[Chunk] = []
    for start, end, kind, symbol, _ in merged:
        s0, e0 = _trim(lines, start, end)
        for w_start, w_end, text in _split_lines(lines[s0:e0], s0 + 1, max_chars):
            chunks.append(_make(file, w_start, w_end, text, kind, symbol))
    return chunks


# ---------------------------------------------------------------------------
# Markdown & plain text
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^#{1,6}\s+(.*)")


def _markdown_chunks(file: SourceFile, max_chars: int) -> list[Chunk]:
    lines = file.content.splitlines()
    sections: list[tuple[int, str | None]] = [(0, None)]
    in_fence = False
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        heading = None if in_fence else _HEADING_RE.match(line)
        if heading and idx > 0:
            sections.append((idx, heading.group(1).strip()[:80]))
        elif heading and idx == 0:
            sections[0] = (0, heading.group(1).strip()[:80])

    chunks: list[Chunk] = []
    for i, (start, title) in enumerate(sections):
        end = sections[i + 1][0] if i + 1 < len(sections) else len(lines)
        s0, e0 = _trim(lines, start, end)
        for w_start, w_end, text in _split_lines(lines[s0:e0], s0 + 1, max_chars):
            chunks.append(_make(file, w_start, w_end, text, "section", title))
    return chunks


def _plain_chunks(file: SourceFile, max_chars: int) -> list[Chunk]:
    lines = file.content.splitlines()
    s0, e0 = _trim(lines, 0, len(lines))
    return [
        _make(file, w_start, w_end, text, "code", None)
        for w_start, w_end, text in _split_lines(lines[s0:e0], s0 + 1, max_chars)
    ]


# ---------------------------------------------------------------------------


def _make(file: SourceFile, start: int, end: int, text: str, kind: str, symbol: str | None) -> Chunk:
    return Chunk(
        id=f"{file.path}:{start}-{end}",
        path=file.path,
        language=file.language,
        start_line=start,
        end_line=end,
        text=text,
        kind=kind,
        symbol=symbol,
    )


_CODE_LANGUAGES = {
    "javascript",
    "typescript",
    "java",
    "kotlin",
    "go",
    "rust",
    "c",
    "cpp",
    "csharp",
    "ruby",
    "php",
    "swift",
    "scala",
}


def chunk_file(file: SourceFile, max_chars: int = 1500) -> list[Chunk]:
    if file.language == "python":
        chunks = _python_chunks(file, max_chars)
        if chunks is not None:
            return chunks
    if file.language in _CODE_LANGUAGES:
        return _code_chunks(file, max_chars)
    if file.language == "markdown":
        return _markdown_chunks(file, max_chars)
    return _plain_chunks(file, max_chars)


def chunk_files(files: list[SourceFile], max_chars: int = 1500) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for file in files:
        for chunk in chunk_file(file, max_chars):
            if chunk.id in seen:  # defensive; ranges should never overlap
                continue
            seen.add(chunk.id)
            chunks.append(chunk)
    return chunks
