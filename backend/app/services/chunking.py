"""Splits source files into retrieval-sized chunks with accurate line ranges.

* Code: syntax-aware, from the file's outline (:mod:`app.services.syntax`: Python's ``ast``,
  tree-sitter for 300+ other languages). One chunk per function or class; a class too big for
  one chunk becomes a header chunk plus one chunk per method; module-level code between
  definitions is grouped; small neighbouring definitions are merged so retrieval doesn't see
  hundreds of two-line chunks. This follows the split-then-merge idea of cAST
  (Zhang et al., 2025, https://arxiv.org/abs/2506.15655).
* Code without a usable grammar: boundary-aware splitting on declaration keywords.
* Markdown: split on headings.
* Everything else: line windows that prefer to break on blank lines.

Every chunk is at most roughly ``max_chars`` long so it fits the embedding model's input. Code
chunks also carry a ``context`` line (enclosing class and signature) that is embedded with them,
so a piece of a long method still says what it belongs to.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from app.services.scanner import SourceFile
from app.services.syntax import Definition, outline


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
    # Where the chunk sits: "class Signer(SigningAlgorithm) › def sign(self, value)". Embedded
    # with the chunk (a cheap, LLM-free form of "contextual retrieval").
    context: str | None = None

    def header(self) -> str:
        label = f" ({self.kind} {self.symbol})" if self.symbol else ""
        return f"File: {self.path} · lines {self.start_line}-{self.end_line}{label}"

    def embedding_text(self) -> str:
        context = f"In: {self.context}\n" if self.context else ""
        return f"{self.header()}\n{context}\n{self.text}"

    @property
    def fingerprint(self) -> str:
        return chunk_fingerprint(self.path, self.kind, self.symbol, self.context, self.text)


def chunk_fingerprint(path: str, kind: str, symbol: str | None, context: str | None, text: str) -> str:
    """Identifies a chunk's content for re-using its embedding when a repo is re-indexed.

    Line numbers are left out on purpose: code that only moved (lines added above it) keeps its
    embedding. They appear in the embedded header, but shifting them changes the vector negligibly.
    """
    digest = hashlib.sha256()
    for part in (path, kind, symbol or "", context or "", text):
        digest.update(part.encode("utf-8", errors="replace"))
        digest.update(b"\x00")
    return digest.hexdigest()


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
# Syntax-aware chunking (any language with an outline)
# ---------------------------------------------------------------------------

# cAST's "merge" step, kept conservative because each chunk's symbol matters here (the knowledge
# graph and source labels use it): only tiny neighbouring definitions (one-line getters, short
# helpers) share a chunk, and only while the merged chunk stays small.
TINY_FRACTION = 10  # a definition under max_chars / 10 is "tiny"
MERGE_FRACTION = 3  # merged chunks stay under max_chars / 3


@dataclass
class _Piece:
    start: int  # 1-based, inclusive
    end: int
    kind: str  # function | class | method | module
    symbol: str | None
    context: str | None
    group: str  # pieces only merge within the same group (top level, or one class)


def _size(lines: list[str], start: int, end: int) -> int:
    return sum(len(line) + 1 for line in lines[start - 1 : end])


def _outline_pieces(lines: list[str], defs: list[Definition], max_chars: int) -> list[_Piece]:
    pieces: list[_Piece] = []
    covered: set[int] = set()

    def emit(piece: _Piece) -> None:
        pieces.append(piece)
        covered.update(range(piece.start, piece.end + 1))

    for d in defs:
        if d.start_line in covered:
            continue
        end = max(d.start_line, min(d.end_line, len(lines)))
        if _size(lines, d.start_line, end) <= max_chars or not d.children:
            emit(_Piece(d.start_line, end, d.kind, d.qualname, d.signature or None, "top"))
            continue
        # Large class: a header chunk (signature, docstring, fields) plus one chunk per method.
        cursor = d.start_line
        for m in sorted(d.children, key=lambda c: c.start_line):
            if m.start_line < cursor:
                continue
            if m.start_line > cursor:
                emit(_Piece(cursor, m.start_line - 1, "class", d.qualname, d.signature or None, d.qualname))
            context = f"{d.signature} › {m.signature}" if d.signature and m.signature else d.signature or None
            m_end = min(m.end_line, end)
            emit(_Piece(m.start_line, m_end, "method", m.qualname, context, d.qualname))
            cursor = m_end + 1
        if cursor <= end:
            emit(_Piece(cursor, end, "class", d.qualname, d.signature or None, d.qualname))

    # Contiguous runs of module-level code (imports, constants, `if __name__ == ...`).
    run_start = None
    for lineno in range(1, len(lines) + 2):
        inside = lineno <= len(lines) and lineno not in covered
        if inside and run_start is None:
            run_start = lineno
        elif not inside and run_start is not None:
            pieces.append(_Piece(run_start, lineno - 1, "module", None, None, "top"))
            run_start = None
    pieces.sort(key=lambda p: p.start)
    return pieces


def _merge_small(lines: list[str], pieces: list[_Piece], max_chars: int) -> list[_Piece]:
    """Merge runs of tiny neighbouring definitions (one-line getters, short helpers)."""
    tiny, limit = max_chars // TINY_FRACTION, max_chars // MERGE_FRACTION
    merged: list[_Piece] = []
    prev_tiny = False
    for piece in pieces:
        if not "".join(lines[piece.start - 1 : piece.end]).strip():
            continue  # blank run between definitions
        prev = merged[-1] if merged else None
        is_tiny = piece.kind != "module" and _size(lines, piece.start, piece.end) <= tiny
        # Pieces are contiguous by construction, so neighbours in the same group can merge.
        if (
            prev is not None
            and is_tiny
            and prev_tiny
            and prev.group == piece.group
            and prev.kind == piece.kind  # getters with getters, helpers with helpers
            and _size(lines, prev.start, piece.end) <= limit
        ):
            if piece.symbol != prev.symbol:
                prev.symbol, prev.context = None, None  # several definitions: no single name
            prev.end = piece.end
        else:
            merged.append(_Piece(**piece.__dict__))
        prev_tiny = is_tiny
    return merged


def _syntax_chunks(file: SourceFile, max_chars: int) -> list[Chunk] | None:
    defs = outline(file.path, file.language, file.content)
    if defs is None:
        return None
    lines = file.content.splitlines()
    pieces = _merge_small(lines, _outline_pieces(lines, defs, max_chars), max_chars)
    chunks: list[Chunk] = []
    for p in pieces:
        s0, e0 = _trim(lines, p.start - 1, p.end)
        if s0 >= e0:
            continue
        windows = _split_lines(lines[s0:e0], s0 + 1, max_chars)
        for i, (w_start, w_end, text) in enumerate(windows):
            # Later windows of a long function don't show its signature, so the context carries it.
            context = p.context
            if len(windows) > 1 and i > 0 and context:
                context = f"{context} (continued)"
            chunks.append(_make(file, w_start, w_end, text, p.kind, p.symbol, context))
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


def _make(
    file: SourceFile, start: int, end: int, text: str, kind: str, symbol: str | None, context: str | None = None
) -> Chunk:
    return Chunk(
        id=f"{file.path}:{start}-{end}",
        path=file.path,
        language=file.language,
        start_line=start,
        end_line=end,
        text=text,
        kind=kind,
        symbol=symbol,
        context=context,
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
    if file.language == "markdown":
        return _markdown_chunks(file, max_chars)
    chunks = _syntax_chunks(file, max_chars)
    if chunks is not None:
        return chunks
    if file.language in _CODE_LANGUAGES:
        return _code_chunks(file, max_chars)  # no grammar available: declaration-keyword heuristics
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
