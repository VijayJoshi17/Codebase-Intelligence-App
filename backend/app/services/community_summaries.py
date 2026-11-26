"""LLM-written titles and summaries for knowledge-graph communities (GraphRAG's global layer)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from app.services.chunking import Chunk
from app.services.knowledge_graph import Community, KnowledgeGraph
from app.services.llm import Embedder, Generator

log = logging.getLogger(__name__)

SYSTEM = """You describe one part of a codebase for engineers who are new to it.
Reply in exactly this format and nothing else:
Title: <3 to 6 words naming what this part does>
Summary: <2 to 4 plain sentences: what this part is responsible for, its most important files and symbols, and how it connects to the rest of the repository>
Use only the information given. Do not invent behaviour."""

MAX_CONTEXT_CHARS = 6000
# Tolerates Markdown decoration models like to add, e.g. "**Title:** Token signing".
_TITLE_RE = re.compile(r"^[\s*#]*title[\s*]*:[\s*]*(.+)$", re.I | re.M)
_END_OF_SUMMARY_RE = re.compile(
    r"\n\s*\n|\n\s*(?:[-*•]|#|\d+\.)\s|\s*\bConnections to the rest of the repository\b", re.I
)
# A sentence ends at . ! or ? followed by whitespace or the end, so "version 2.0" stays whole.
_SENTENCE_RE = re.compile(r"(?:[^.!?]|[.!?](?!\s|$))+(?:[.!?]+)?\s*")
_SUMMARY_RE = re.compile(r"^[\s*#]*summary[\s*]*:[\s*]*(.+)", re.I | re.M | re.S)


def community_context(
    repo_name: str, community: Community, kg: KnowledgeGraph, chunks_by_path: dict[str, list[Chunk]]
) -> str:
    lines = [f"Repository: {repo_name}", f"This part contains {len(community.files)} files."]
    budget = MAX_CONTEXT_CHARS
    for path in community.files[:15]:
        symbols = [s.qualname for s in kg.symbols_of(path)][:10]
        first = chunks_by_path.get(path, [])
        excerpt = first[0].text[:400] if first else ""
        block = f"\n## {path}\nDefines: {', '.join(symbols) or 'nothing (data, docs or config)'}\n{excerpt}"
        if len(block) > budget:
            break
        budget -= len(block)
        lines.append(block)

    # Relationships with other communities, by their files.
    outside_calls = set()
    members = set(community.files)
    for src, dst in kg.calls:
        a, b = kg.symbols[src], kg.symbols[dst]
        if a.path in members and b.path not in members:
            outside_calls.add(f"{a.qualname} calls {b.qualname} ({b.path})")
        elif b.path in members and a.path not in members:
            outside_calls.add(f"{b.qualname} is called by {a.qualname} ({a.path})")
    if outside_calls:
        lines.append("\nConnections to the rest of the repository:\n" + "\n".join(sorted(outside_calls)[:15]))
    return "\n".join(lines)


def parse_summary(text: str) -> tuple[str, str] | None:
    title = _TITLE_RE.search(text)
    summary = _SUMMARY_RE.search(text)
    if not title or not summary:
        return None
    clean_title = title.group(1).strip().strip("*#\"' ").rstrip(".")[:80]
    # Models sometimes echo parts of the prompt after the summary ("Connections to the rest of
    # the repository:", a bullet list). Keep the first paragraph, at most four sentences.
    body = _END_OF_SUMMARY_RE.split(summary.group(1).strip(), maxsplit=1)[0]
    sentences = _SENTENCE_RE.findall(" ".join(body.split()))
    clean_summary = "".join(sentences[:4]).strip()[:700]
    return (clean_title, clean_summary) if clean_title and clean_summary else None


def summarize_communities(
    kg: KnowledgeGraph,
    chunks: list[Chunk],
    repo_name: str,
    generator: Generator,
    embedder: Embedder,
    limit: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> None:
    """Fill in LLM titles/summaries for the largest ``limit`` communities and embed all of them.

    Failures are not fatal: a community keeps its structural fallback summary.
    """
    chunks_by_path: dict[str, list[Chunk]] = {}
    for chunk in sorted(chunks, key=lambda c: (c.path, c.start_line)):
        chunks_by_path.setdefault(chunk.path, []).append(chunk)

    targets = [c for c in kg.communities if len(c.files) > 0][: max(0, limit)]
    for done, community in enumerate(targets, 1):
        try:
            prompt = community_context(repo_name, community, kg, chunks_by_path)
            reply = "".join(generator.stream(SYSTEM, [], prompt))
            parsed = parse_summary(reply)
            if parsed:
                community.title, community.summary = parsed
                community.generated = True
        except Exception as exc:  # noqa: BLE001 - keep the fallback summary
            log.warning("Summarising community %d failed: %s", community.id, exc)
        if on_progress:
            on_progress(done, len(targets))

    texts = [f"{c.title}\n{c.summary}\nFiles: {', '.join(c.files[:20])}" for c in kg.communities]
    if texts:
        vectors = embedder.embed_documents(texts)
        for community, vector in zip(kg.communities, vectors, strict=True):
            community.embedding = vector
