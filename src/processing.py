import ast
import re
import os
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

EMBED_MODEL = "gemini-embedding-001"
MAX_CHUNK_CHARS = 1500


def _python_chunks(path: str, content: str) -> list[dict]:
    """Split Python source into top-level function/class chunks via AST."""
    chunks = []
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    lines = content.splitlines(keepends=True)

    def node_text(node):
        start = node.lineno - 1
        end = node.end_lineno
        return "".join(lines[start:end])

    top_nodes = [n for n in ast.walk(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                 and not any(isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                             for p in ast.walk(tree) if n in ast.walk(p) and p is not n)]

    # Collect module-level nodes only (direct children of Module)
    top_nodes = [n for n in ast.iter_child_nodes(tree)
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    covered_lines = set()
    for node in top_nodes:
        text = node_text(node)
        covered_lines.update(range(node.lineno, node.end_lineno + 1))
        chunks.append({"id": f"{path}::{node.lineno}", "text": f"# File: {path}\n\n{text}", "path": path})

    # Module-level code not inside any function/class
    module_lines = [l for i, l in enumerate(lines, 1) if i not in covered_lines]
    module_text = "".join(module_lines).strip()
    if module_text:
        chunks.append({"id": f"{path}::module", "text": f"# File: {path}\n\n{module_text}", "path": path})

    return chunks


def _regex_chunks(path: str, content: str) -> list[dict]:
    """Split by function/class boundaries using regex, fallback to size-based."""
    # Patterns for common languages
    pattern = re.compile(
        r'(?:^|\n)(?=\s*(?:function |def |class |func |public |private |protected |async function ))',
        re.MULTILINE
    )
    parts = pattern.split(content)
    if len(parts) <= 1:
        # No boundaries found — split by size with line awareness
        return _size_chunks(path, content)

    chunks = []
    search_offset = 0
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > MAX_CHUNK_CHARS:
            chunks.extend(_size_chunks(path, part))
        else:
            line_start = content.find(part, search_offset)
            lineno = content[:line_start].count("\n") + 1 if line_start != -1 else len(chunks) + 1
            search_offset = line_start + len(part) if line_start != -1 else search_offset
            chunks.append({"id": f"{path}::{lineno}", "text": f"# File: {path}\n\n{part}", "path": path})
    return chunks


def _size_chunks(path: str, content: str) -> list[dict]:
    """Last-resort: split on blank lines, respecting MAX_CHUNK_CHARS."""
    paragraphs = re.split(r'\n{2,}', content)
    chunks, current, start_line = [], [], 1
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > MAX_CHUNK_CHARS and current:
            text = "\n\n".join(current)
            chunks.append({"id": f"{path}::{start_line}", "text": f"# File: {path}\n\n{text}", "path": path})
            start_line += text.count("\n") + 2
            current, current_len = [], 0
        current.append(para)
        current_len += len(para)

    if current:
        text = "\n\n".join(current)
        chunks.append({"id": f"{path}::{start_line}", "text": f"# File: {path}\n\n{text}", "path": path})

    return chunks


def chunk_file(file: dict) -> list[dict]:
    path, content = file["path"], file["content"]
    ext = os.path.splitext(path)[-1].lower()

    if ext == ".py":
        chunks = _python_chunks(path, content)
        if chunks:
            return chunks

    if ext in {".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".cpp", ".c", ".cs", ".rb", ".php"}:
        return _regex_chunks(path, content)

    return _size_chunks(path, content)


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return [e.values for e in response.embeddings]


def embed_query(query: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return response.embeddings[0].values
