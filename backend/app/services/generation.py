"""Prompt construction and streaming answer generation."""

from __future__ import annotations

from collections.abc import Iterator

from app.services.graph import Graph, graph_summary
from app.services.llm import ChatTurn, Generator
from app.services.retrieval import RetrievedChunk

SYSTEM_PROMPT = """You are an expert software engineer helping someone understand the GitHub repository "{repo}".

Rules:
- Answer using ONLY the numbered code context and the file relationship map provided with each question. Do not invent files, functions or behaviour.
- When you refer to code, cite it as `path/to/file.ext:START-END` using the line ranges shown in the context headers.
- Prefer short, technical answers. Use Markdown, and fenced code blocks with a language tag when quoting code.
- If the context does not contain enough information to answer, say so plainly and suggest what to look for instead.
- Earlier messages in the conversation may refer to code that is not in the current context; you may use them for continuity."""

MAX_HISTORY_CHARS = 2000


def build_prompt(question: str, retrieved: list[RetrievedChunk], graph: Graph) -> str:
    blocks = []
    for i, item in enumerate(retrieved, 1):
        chunk = item.chunk
        note = " — related file" if item.match == "related" else ""
        blocks.append(f"[{i}] {chunk.header()}{note}\n```{chunk.language}\n{chunk.text}\n```")
    context = "\n\n".join(blocks) or "(no matching code found)"

    relationships = graph_summary(graph, [item.chunk.path for item in retrieved])
    graph_section = f"\n\n## File relationship map\n{relationships}" if relationships else ""

    return f"## Code context\n{context}{graph_section}\n\n## Question\n{question}"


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
    retrieved: list[RetrievedChunk],
    graph: Graph,
    history: list[ChatTurn],
    max_history_turns: int,
) -> Iterator[str]:
    yield from generator.stream(
        SYSTEM_PROMPT.format(repo=repo_name),
        trim_history(history, max_history_turns),
        build_prompt(question, retrieved, graph),
    )
