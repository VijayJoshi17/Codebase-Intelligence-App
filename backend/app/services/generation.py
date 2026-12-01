"""Prompt construction and streaming answer generation."""

from __future__ import annotations

from collections.abc import Iterator

from app.services.graph import Graph, graph_summary
from app.services.llm import ChatTurn, Generator
from app.services.retrieval import Retrieval

SYSTEM_PROMPT = """You are an expert software engineer helping someone understand the GitHub repository "{repo}".

Rules:
- Answer using ONLY the context provided with each question: the numbered code excerpts, the module summaries and the code graph (which functions call which, and which files import which). Do not invent files, functions or behaviour.
- For broad questions about purpose or structure, lean on the module summaries; for specific questions, lean on the code and the call relationships.
- When you refer to code, cite it as `path/to/file.ext:START-END` using the line ranges shown in the context headers.
- Prefer short, technical answers. Use Markdown, and fenced code blocks with a language tag when quoting code.
- If the context does not contain enough information to answer, say so plainly and suggest what to look for instead.
- When git history is given, use the commit messages to explain why code is the way it is, and cite commits by their short hash.
- Earlier messages in the conversation may refer to code that is not in the current context; you may use them for continuity."""

MAX_HISTORY_CHARS = 2000


def build_prompt(question: str, retrieval: Retrieval, graph: Graph, standalone: str | None = None) -> str:
    blocks = []
    for i, item in enumerate(retrieval.chunks, 1):
        chunk = item.chunk
        note = f" ({item.note})" if item.note else ""
        blocks.append(f"[{i}] {chunk.header()}{note}\n```{chunk.language}\n{chunk.text}\n```")
    context = "\n\n".join(blocks) or "(no matching code found)"
    sections = [f"## Code context\n{context}"]

    if retrieval.communities:
        modules = [
            f"- {c.title} ({len(c.files)} files, e.g. {', '.join(c.files[:4])}): {c.summary}"
            for c in retrieval.communities
        ]
        sections.append(
            "## Modules of this repository (community summaries from the code graph)\n" + "\n".join(modules)
        )

    if retrieval.repo_map:
        sections.append(
            "## Repository map (the most central files and their key symbols, most important first)\n"
            + retrieval.repo_map
        )

    if retrieval.relations:
        sections.append("## Code graph: calls between the symbols above\n" + "\n".join(retrieval.relations))

    if retrieval.history:
        sections.append(
            "## Git history of the code above (the commits that wrote its current lines)\n"
            + "\n\n".join(retrieval.history)
        )

    imports = graph_summary(graph, [item.chunk.path for item in retrieval.chunks])
    if imports:
        sections.append(f"## File imports\n{imports}")

    if standalone and standalone != question:
        sections.append(f"## Question\n{question}\n\n(In the context of this conversation, this asks: {standalone})")
    else:
        sections.append(f"## Question\n{question}")
    return "\n\n".join(sections)


def trim_history(history: list[ChatTurn], max_turns: int) -> list[ChatTurn]:
    recent = [t for t in history if t.content.strip()][-max_turns:] if max_turns > 0 else []
    # Gemini expects the conversation to start with a user turn.
    while recent and recent[0].role != "user":
        recent = recent[1:]
    return [ChatTurn(t.role, t.content[:MAX_HISTORY_CHARS]) for t in recent]


def stream_answer(
    generator: Generator,
    repo_name: str,
    question: str,
    retrieval: Retrieval,
    graph: Graph,
    history: list[ChatTurn],
    max_history_turns: int,
    standalone: str | None = None,
) -> Iterator[str]:
    yield from generator.stream(
        SYSTEM_PROMPT.format(repo=repo_name),
        trim_history(history, max_history_turns),
        build_prompt(question, retrieval, graph, standalone),
    )
