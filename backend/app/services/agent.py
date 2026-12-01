"""Agentic RAG ("Deep" mode): the model researches the repository with tools before answering.

Instead of one fixed retrieval pass, the model runs a short loop. It decides what to look up
(search the code, look up a symbol, read a range of lines, follow callers and callees, list the
modules), reads the results, and stops when it can answer. Each tool call is streamed to the UI
as a step, and everything the agent read becomes the answer's sources.

Models with native tool calling (Gemini, and Ollama models such as qwen2.5-coder or llama3.1) use
it directly. Others fall back to a small JSON protocol over plain text generation.
"""

from __future__ import annotations

import difflib
import json
import logging
import posixpath
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from app.core.config import Settings
from app.services.generation import SYSTEM_PROMPT, build_prompt, trim_history
from app.services.graph import Graph
from app.services.history import RepoHistory, render_range
from app.services.knowledge_graph import Community, KnowledgeGraph, Symbol
from app.services.llm import AgentMessage, AgentReply, ChatTurn, Generator, ToolCall, ToolSpec, ToolsUnsupported
from app.services.repo_map import central_files, ensure_ranked, render_repo_map
from app.services.retrieval import Retrieval, RetrievedChunk, Retriever
from app.services.vector_store import StoredChunk, VectorStore

log = logging.getLogger(__name__)

MAX_READ_LINES = 160
MAX_EVIDENCE = 16
# The agent starts from the same GraphRAG search Fast mode uses, so it never has less to go on.
SEED_RESULTS = 6

AGENT_SYSTEM = """You are researching the GitHub repository "{repo}" to answer the user's question. You cannot see the code until you use the tools.

How to work:
- If the question names a function, class or method, start with find_symbol or read_symbol.
- If it asks about a concept or behaviour, start with search_code using words likely to appear in the code.
- If it asks about the purpose or structure of the project, start with repo_map (the most central files and their key symbols), then list_modules.
- If it asks why code is the way it is, or when or by whom it changed, read the code, then use get_history on it.
- Read code before relying on it. Follow calls with get_callees or get_callers when the answer depends on what happens next.
- Use at most {max_steps} tool calls in total, then answer. Stop as soon as you can answer.

When you answer, do not call a tool. Reply in Markdown, cite code as `path/to/file.ext:START-END` using the line numbers you read, and state only what the code you read shows. Explain in your own words: never copy tool results into the answer or write tool markup such as <tool_response>."""

JSON_PROTOCOL = """

You can call one tool per reply. To call a tool, reply with only a JSON object, for example:
{{"tool": "search_code", "args": {{"query": "parse config"}}}}
When you are ready to answer, reply with: {{"answer": "<your Markdown answer>"}}

Tools:
{tools}"""


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required}


TOOLS = [
    ToolSpec(
        "search_code",
        "Search the repository's code and docs by meaning and by identifier names. Returns the best matching excerpts with their file and line range.",
        _schema(
            {
                "query": {
                    "type": "string",
                    "description": "What to look for, e.g. 'retry with backoff' or 'parse_config'",
                }
            },
            ["query"],
        ),
    ),
    ToolSpec(
        "find_symbol",
        "Look up functions, classes or methods by name (exact or partial). Returns where each is defined and how many callers and callees it has.",
        _schema({"name": {"type": "string", "description": "e.g. 'Signer.sign' or 'unsign'"}}, ["name"]),
    ),
    ToolSpec(
        "read_symbol",
        "Read the source code of a function, class or method by name.",
        _schema({"name": {"type": "string"}}, ["name"]),
    ),
    ToolSpec(
        "read_code",
        "Read lines of a file. Without a line range, returns the start of the file.",
        _schema(
            {
                "path": {"type": "string", "description": "File path as shown in other results"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            ["path"],
        ),
    ),
    ToolSpec(
        "get_callees",
        "List the functions and methods that a given function or method calls.",
        _schema({"name": {"type": "string"}}, ["name"]),
    ),
    ToolSpec(
        "get_callers",
        "List the functions and methods that call a given function or method.",
        _schema({"name": {"type": "string"}}, ["name"]),
    ),
    ToolSpec(
        "repo_map",
        "Show the repository's most central files (ranked by how much they use and are used by the rest of the code)"
        " with their key classes and functions as signatures. Best first step for questions about structure.",
        _schema({}, []),
    ),
    ToolSpec(
        "list_modules",
        "List the repository's modules (groups of related files found in the code graph) with a summary of each.",
        _schema({}, []),
    ),
    ToolSpec(
        "get_history",
        "Git history of code: the commits that wrote the current lines of a function, class or method (by name),"
        " or of a file's line range, with their messages, authors and dates. Use it for why/when/who questions.",
        _schema(
            {
                "name": {"type": "string", "description": "A function, class or method, e.g. 'Signer.sign'"},
                "path": {"type": "string", "description": "Or a file path"},
                "start_line": {"type": "integer"},
                "end_line": {"type": "integer"},
            },
            [],
        ),
    ),
    ToolSpec(
        "list_files",
        "List indexed files, optionally only those under a folder.",
        _schema({"folder": {"type": "string", "description": "e.g. 'src/app/api'"}}, []),
    ),
]


@dataclass
class Step:
    index: int
    tool: str
    title: str
    detail: str = ""
    location: dict | None = None  # {"path", "start", "end"} when the step points at code
    error: bool = False

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "tool": self.tool,
            "title": self.title,
            "detail": self.detail,
            "location": self.location,
            "error": self.error,
        }


def _numbered(chunk: StoredChunk, start: int | None = None, end: int | None = None) -> str:
    lines = chunk.text.splitlines()
    out = []
    for i, line in enumerate(lines):
        n = chunk.start_line + i
        if (start is None or n >= start) and (end is None or n <= end):
            out.append(f"{n:>5}  {line}")
    return "\n".join(out)


@dataclass
class CodeTools:
    """Executes tool calls against one repository and remembers what the agent has seen."""

    repo_id: str
    retriever: Retriever
    store: VectorStore
    kg: KnowledgeGraph | None
    graph: Graph
    evidence: dict[str, RetrievedChunk] = field(default_factory=dict)
    modules: dict[int, Community] = field(default_factory=dict)
    history: RepoHistory | None = None

    # -- helpers ---------------------------------------------------------------
    def _remember(self, chunk: StoredChunk, note: str, priority: bool = False) -> None:
        if chunk.id in self.evidence and not priority:
            return
        entry = RetrievedChunk(chunk, "agent", None, note)
        if priority and chunk.id in self.evidence:
            self.evidence.pop(chunk.id)
        self.evidence[chunk.id] = entry

    def _resolve_path(self, path: str) -> str | None:
        path = path.strip().lstrip("./")
        known = list(self.graph.keys())
        if path in self.graph:
            return path
        return next((p for p in known if p.endswith("/" + path)), None)

    def _similar_paths(self, path: str, limit: int = 3) -> list[str]:
        """Close matches for a mistyped path, by full path and by file name."""
        known = list(self.graph.keys())
        by_name = {}
        for p in known:
            by_name.setdefault(posixpath.basename(p).lower(), p)
        names = difflib.get_close_matches(posixpath.basename(path).lower(), list(by_name), n=limit, cutoff=0.6)
        full = difflib.get_close_matches(path, known, n=limit, cutoff=0.5)
        return list(dict.fromkeys([*full, *(by_name[n] for n in names)]))[:limit]

    def _symbols(self, name: str, limit: int = 8) -> list[Symbol]:
        if not self.kg:
            return []
        name = name.strip().strip("`()")
        exact = self.kg.find(name) or (self.kg.find(name.rsplit(".", 1)[-1]) if "." in name else [])
        if exact:
            return exact[:limit]
        lowered = name.lower()
        partial = [s for s in self.kg.symbols.values() if lowered in s.qualname.lower()]
        return sorted(partial, key=lambda s: (len(s.qualname), s.qualname))[:limit]

    def _describe(self, sym: Symbol) -> str:
        callers = len(self.kg.callers(sym.id)) if self.kg else 0
        callees = len(self.kg.callees(sym.id)) if self.kg else 0
        return f"{sym.qualname} ({sym.kind}) {sym.path}:{sym.start_line}-{sym.end_line}, {callers} callers, {callees} callees"

    def _read_range(self, path: str, start: int | None, end: int | None, note: str) -> tuple[str, dict | None]:
        chunks = self.store.all_chunks(self.repo_id, path=path)
        if not chunks:
            return f"{path} has no indexed content.", None
        if start is None:
            start = chunks[0].start_line
        if end is None or end < start:
            end = start + MAX_READ_LINES - 1
        end = min(end, start + MAX_READ_LINES - 1)
        parts = []
        for chunk in chunks:
            if chunk.end_line < start or chunk.start_line > end:
                continue
            self._remember(chunk, note, priority=True)
            parts.append(_numbered(chunk, start, end))
        if not parts:
            nearest = min(chunks, key=lambda c: abs(c.start_line - start))
            self._remember(nearest, note, priority=True)
            parts.append(_numbered(nearest))
            start, end = nearest.start_line, nearest.end_line
        return f"{path} lines {start}-{end}:\n" + "\n".join(parts), {"path": path, "start": start, "end": end}

    # -- dispatch --------------------------------------------------------------
    def run(self, name: str, args: dict, index: int) -> tuple[str, Step]:
        handler = getattr(self, f"_tool_{name}", None)
        if not handler:
            return f"Unknown tool '{name}'. Available: {', '.join(t.name for t in TOOLS)}.", Step(
                index, name, f"Unknown tool {name}", error=True
            )
        try:
            return handler(index, **{k: v for k, v in (args or {}).items() if v not in (None, "")})
        except TypeError as exc:
            return f"Bad arguments for {name}: {exc}", Step(
                index, name, f"Called {name} with bad arguments", error=True
            )

    def _tool_search_code(self, index: int, query: str = "", **_) -> tuple[str, Step]:
        if not query:
            return "Provide a query.", Step(index, "search_code", "Searched without a query", error=True)
        hits = self.retriever.search(self.repo_id, query, 6)
        lines = []
        for hit in hits:
            c = hit.chunk
            self._remember(c, f"search: {query}")
            preview = "\n".join(f"      {line}" for line in c.text.splitlines()[:6])
            lines.append(f"- {c.path}:{c.start_line}-{c.end_line}{f' ({c.symbol})' if c.symbol else ''}\n{preview}")
        text = "\n".join(lines) or "No matches."
        return text, Step(index, "search_code", f"Searched for “{query}”", f"{len(hits)} results")

    def _tool_find_symbol(self, index: int, name: str = "", **_) -> tuple[str, Step]:
        found = self._symbols(name)
        text = "\n".join(self._describe(s) for s in found) or f"No symbol matching '{name}'. Try search_code."
        detail = f"{len(found)} {'match' if len(found) == 1 else 'matches'}" if found else "no match"
        return text, Step(index, "find_symbol", f"Looked up {name}", detail)

    def _tool_read_symbol(self, index: int, name: str = "", **_) -> tuple[str, Step]:
        found = self._symbols(name, limit=3)
        if not found:
            return f"No symbol matching '{name}'. Try search_code.", Step(
                index, "read_symbol", f"Looked for {name}", "no match", error=True
            )
        sym = found[0]
        text, location = self._read_range(sym.path, sym.start_line, sym.end_line, f"read {sym.qualname}")
        others = f"\n\nOther matches: {', '.join(self._describe(s) for s in found[1:])}" if len(found) > 1 else ""
        return text + others, Step(index, "read_symbol", f"Read {sym.qualname}", f"{sym.path}", location)

    def _tool_read_code(
        self, index: int, path: str = "", start_line: int | None = None, end_line: int | None = None, **_
    ) -> tuple[str, Step]:
        resolved = self._resolve_path(path)
        if not resolved:
            hint = self._similar_paths(path)
            text = f"No indexed file '{path}'." + (
                f" Did you mean: {', '.join(hint)}?" if hint else " Use list_files or search_code."
            )
            return text, Step(index, "read_code", f"Tried to read {path}", "not found", error=True)
        start = int(start_line) if start_line is not None else None
        end = int(end_line) if end_line is not None else None
        text, location = self._read_range(resolved, start, end, "read")
        title = f"Read {resolved}" + (f":{location['start']}–{location['end']}" if location else "")
        return text, Step(index, "read_code", title, "", location)

    def _neighbours(self, index: int, name: str, direction: str) -> tuple[str, Step]:
        tool = "get_callees" if direction == "callees" else "get_callers"
        found = self._symbols(name, limit=3)
        if not found or not self.kg:
            return f"No symbol matching '{name}'.", Step(index, tool, f"Looked for {name}", "no match", error=True)
        lines, total = [], 0
        for sym in found:
            ids = self.kg.callees(sym.id) if direction == "callees" else self.kg.callers(sym.id)
            total += len(ids)
            names = [self._describe(self.kg.symbols[i]) for i in ids[:12]]
            verb = "calls" if direction == "callees" else "is called by"
            lines.append(
                f"{sym.qualname} {verb}:\n"
                + ("\n".join(f"- {n}" for n in names) if names else "- nothing found in this repository")
            )
        title = (
            f"Found what {found[0].qualname} calls"
            if direction == "callees"
            else f"Found callers of {found[0].qualname}"
        )
        return "\n".join(lines), Step(index, tool, title, f"{total} {'call' if total == 1 else 'calls'}")

    def _tool_get_callees(self, index: int, name: str = "", **_) -> tuple[str, Step]:
        return self._neighbours(index, name, "callees")

    def _tool_get_callers(self, index: int, name: str = "", **_) -> tuple[str, Step]:
        return self._neighbours(index, name, "callers")

    def _tool_repo_map(self, index: int, **_) -> tuple[str, Step]:
        if not self.kg:
            return "No repo map: this repository has no code graph.", Step(
                index, "repo_map", "Looked for a repo map", "none", error=True
            )
        ensure_ranked(self.kg, self.graph)
        files = central_files(self.kg, 12)
        text = render_repo_map(self.kg)
        return text or "No central files were found.", Step(
            index, "repo_map", "Read the repo map", f"{len(files)} central files"
        )

    def _tool_list_modules(self, index: int, **_) -> tuple[str, Step]:
        communities = self.kg.communities if self.kg else []
        for c in communities[:12]:
            self.modules[c.id] = c
        text = "\n".join(
            f"- {c.title} ({len(c.files)} files, e.g. {', '.join(c.files[:4])}): {c.summary}" for c in communities[:20]
        )
        return text or "No modules were found.", Step(
            index, "list_modules", "Listed modules", f"{len(communities)} modules"
        )

    def _tool_get_history(
        self,
        index: int,
        name: str = "",
        path: str = "",
        start_line: int | None = None,
        end_line: int | None = None,
        **_,
    ) -> tuple[str, Step]:
        if not self.history:
            return (
                "No git history was recorded for this repository (re-index with GIT_HISTORY_COMMITS above 0).",
                Step(index, "get_history", "Looked for git history", "none recorded", error=True),
            )
        label = None
        if name:
            found = self._symbols(name, limit=1)
            if not found:
                return f"No symbol matching '{name}'.", Step(
                    index, "get_history", f"Looked for {name}", "no match", error=True
                )
            sym = found[0]
            target, start, end, label = sym.path, sym.start_line, sym.end_line, sym.qualname
        elif path:
            target = self._resolve_path(path)
            if not target:
                return f"No indexed file '{path}'.", Step(
                    index, "get_history", f"Looked for {path}", "not found", error=True
                )
            start = int(start_line) if start_line is not None else 1
            end = int(end_line) if end_line is not None else 10**6
        else:
            return "Give a name or a path.", Step(index, "get_history", "Asked for history", "no target", error=True)
        text = render_range(self.history, target, start, min(end, 10**6), label)
        commits = len([c for c, _ in self.history.lines_by_commit(target, start, end) if c])
        what = label or target
        return text, Step(
            index,
            "get_history",
            f"Read the history of {what}",
            f"{commits} commit{'s' if commits != 1 else ''}",
            {"path": target, "start": start, "end": end} if end < 10**6 else None,
        )

    def _tool_list_files(self, index: int, folder: str = "", **_) -> tuple[str, Step]:
        prefix = folder.strip().strip("/")
        # Match the folder anywhere in the path, so "itsdangerous" finds "src/itsdangerous/...".
        paths = sorted(p for p in self.graph if not prefix or f"/{prefix}/" in f"/{p}" or p == prefix)
        text = "\n".join(paths[:80]) + (f"\n... and {len(paths) - 80} more" if len(paths) > 80 else "")
        return text or f"No files under '{folder}'.", Step(
            index, "list_files", f"Listed files{f' in {prefix}' if prefix else ''}", f"{len(paths)} files"
        )


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

_JSON_RE = re.compile(r"\{.*\}", re.S)


_TOOL_NAMES = {t.name for t in TOOLS}


def _clean_args(raw: object) -> dict:
    """Arguments as small models write them: a dict, a JSON string, or values wrapped like
    {"type": "string", "value": "x"} (copied from the schema)."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    if not isinstance(raw, dict):
        return {}
    cleaned = {}
    for key, value in raw.items():
        if isinstance(value, dict) and "value" in value:
            value = value["value"]
        cleaned[key] = value
    return cleaned


def _json_objects(text: str) -> Iterator[dict]:
    decoder = json.JSONDecoder()
    index = text.find("{")
    while index != -1:
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            index = text.find("{", index + 1)
            continue
        if isinstance(value, dict):
            yield value
        index = text.find("{", end)


def tool_calls_in_text(text: str) -> list[ToolCall]:
    """Tool calls a model wrote as JSON text instead of using native tool calling.

    Small local models (e.g. qwen2.5-coder:3b) often reply with
    ``{"name": "find_symbol", "arguments": {...}}`` in the message content. Only objects that
    name one of the agent's tools count, so ordinary answers are never mistaken for calls.
    """
    calls = []
    for obj in _json_objects(text):
        target = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = target.get("name") or target.get("tool")
        if isinstance(name, str) and name in _TOOL_NAMES:
            args = target.get("arguments", target.get("args", target.get("parameters", {})))
            calls.append(ToolCall(f"text_{len(calls)}", name, _clean_args(args)))
    return calls


def parse_json_action(text: str) -> AgentReply:
    """Parse a reply of the JSON protocol. Anything unparsable counts as a final answer."""
    match = _JSON_RE.search(text)
    if match:
        try:
            data = json.loads(match.group(0))
        except ValueError:
            data = None
        if isinstance(data, dict):
            if data.get("tool"):
                return AgentReply("", [ToolCall("json_0", str(data["tool"]), _clean_args(data.get("args", {})))])
            if isinstance(data.get("answer"), str):
                return AgentReply(data["answer"], [])
    calls = tool_calls_in_text(text)
    if calls:
        return AgentReply("", calls[:1])
    return AgentReply(text.strip(), [])


_CITATION_RE = re.compile(r"[\w./-]+\.\w+:\d+")
_TOOL_MARKUP_RE = re.compile(r"</?tool_(response|call|result)>|<\|im_start\|>|^\s*\[?Result of \w+", re.I | re.M)


def usable_answer(text: str, has_evidence: bool) -> bool:
    """Whether the agent's own final text can be shown as the answer.

    Small models sometimes imitate tool output (e.g. ``<tool_response>`` with pasted code) or
    answer without citing anything they read. Those answers are rewritten from the evidence.
    """
    if not text.strip():
        return False
    if _TOOL_MARKUP_RE.search(text) or tool_calls_in_text(text):
        return False
    return not has_evidence or bool(_CITATION_RE.search(text))


def _chunks(text: str) -> Iterator[str]:
    """Split a finished answer into small pieces so it still streams into the UI."""
    yield from re.findall(r"\S+\s*|\s+", text)


class Agent:
    def __init__(self, settings: Settings, retriever: Retriever, store: VectorStore, generator: Generator):
        self.settings = settings
        self.retriever = retriever
        self.store = store
        self.generator = generator

    def _json_turn(self, system: str, messages: list[AgentMessage]) -> AgentReply:
        tool_docs = "\n".join(
            f"- {t.name}({', '.join(t.parameters.get('properties', {}))}): {t.description}" for t in TOOLS
        )
        transcript = []
        for m in messages:
            if m.role == "user":
                transcript.append(m.content)
            elif m.role == "assistant":
                calls = "; ".join(json.dumps({"tool": c.name, "args": c.arguments}) for c in m.tool_calls)
                transcript.append(f"You called: {calls}" if calls else m.content)
            else:
                transcript.append(f"Result of {m.tool_name}:\n{m.content}")
        reply = "".join(
            self.generator.stream(system + JSON_PROTOCOL.format(tools=tool_docs), [], "\n\n".join(transcript))
        )
        return parse_json_action(reply)

    def run(
        self,
        repo_id: str,
        repo_name: str,
        question: str,
        history: list[ChatTurn],
        kg: KnowledgeGraph | None,
        graph: Graph,
        standalone: str | None = None,
        expansion: str | None = None,
        git_history: RepoHistory | None = None,
    ) -> Iterator[dict]:
        """Yields ``step`` events, then one ``sources`` event, then answer ``token`` events.

        ``standalone`` is the question rewritten to stand on its own (a follow-up's "that"
        replaced with what it refers to); it steers the research, while ``question`` is answered.
        """
        standalone = standalone or question
        max_steps = max(1, self.settings.agent_max_steps)
        tools = CodeTools(repo_id, self.retriever, self.store, kg, graph, history=git_history)
        system = AGENT_SYSTEM.format(repo=repo_name, max_steps=max_steps)

        earlier = trim_history(history, self.settings.history_turns)
        context = ""
        if earlier:
            context = (
                "Earlier in this conversation:\n"
                + "\n".join(f"{t.role.capitalize()}: {t.content[:600]}" for t in earlier)
                + "\n\n"
            )
        asked = f"Question: {question}"
        if standalone != question:
            asked += f"\n(In the context of this conversation, this asks: {standalone})"
        # Start from Fast mode's GraphRAG search. Small models in particular pick worse first
        # steps than the index does; seeding means Deep mode never has less evidence than Fast.
        # A follow-up is searched with its standalone rewrite plus the user's own wording.
        query = question if standalone == question else f"{standalone}\n{question}"
        initial = self.retriever.retrieve(repo_id, query, expansion=expansion)
        seed = initial.chunks[:SEED_RESULTS]
        for item in seed:
            tools.evidence[item.chunk.id] = item
        for community in initial.communities:
            tools.modules[community.id] = community
        yield {
            "type": "step",
            "step": Step(0, "retrieve", "Searched the index", f"{len(seed)} results").to_dict(),
        }
        previews = []
        for item in seed:
            c = item.chunk
            body = "\n".join(f"      {line}" for line in c.text.splitlines()[:8])
            previews.append(f"- {c.path}:{c.start_line}-{c.end_line}{f' ({c.symbol})' if c.symbol else ''}\n{body}")
        found = "\n".join(previews) or "(nothing)"
        messages = [
            AgentMessage(
                "user",
                f"{context}{asked}\n\n"
                f"A search of the index already found these excerpts. Read further with the tools only if they "
                f"are not enough to answer:\n{found}",
            )
        ]

        native = callable(getattr(self.generator, "chat_tools", None))
        answer, calls_made, rounds = "", 0, 0
        while calls_made < max_steps and rounds < max_steps + 2:
            rounds += 1
            try:
                reply = (
                    self.generator.chat_tools(system, messages, TOOLS) if native else self._json_turn(system, messages)
                )
            except ToolsUnsupported:
                log.info("Model has no native tool calling; using the JSON protocol")
                native = False
                continue
            if not reply.tool_calls and native:
                recovered = tool_calls_in_text(reply.text)
                if recovered:
                    reply = AgentReply("", recovered)
            if not reply.tool_calls:
                answer = reply.text
                break
            accepted = reply.tool_calls[: max_steps - calls_made]
            messages.append(AgentMessage("assistant", reply.text, accepted))
            for call in accepted:
                calls_made += 1
                result, step = tools.run(call.name, call.arguments, calls_made)
                yield {"type": "step", "step": step.to_dict()}
                messages.append(AgentMessage("tool", result, tool_name=call.name, tool_call_id=call.id))

        # What the agent found itself comes first (most recent first), then the remaining seed results.
        found_by_agent = [v for v in tools.evidence.values() if v.match == "agent"][::-1]
        rest_of_seed = [tools.evidence[i.chunk.id] for i in seed if tools.evidence[i.chunk.id].match != "agent"]
        evidence = found_by_agent[: MAX_EVIDENCE - len(rest_of_seed)] + rest_of_seed
        retrieval = Retrieval(chunks=evidence, communities=list(tools.modules.values()))
        if kg:
            retrieval.relations = self.retriever.relations(kg, evidence)
        yield {"type": "sources", "retrieval": retrieval}

        if usable_answer(answer, bool(evidence)):
            for piece in _chunks(answer):
                yield {"type": "token", "text": piece}
            return
        # Out of steps (or the model never answered): write the answer from everything gathered.
        prompt = build_prompt(question, retrieval, graph, standalone)
        for token in self.generator.stream(SYSTEM_PROMPT.format(repo=repo_name), earlier, prompt):
            yield {"type": "token", "text": token}
