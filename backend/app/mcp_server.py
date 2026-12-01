"""MCP server: lets coding agents (Claude Code, Cursor, Claude Desktop...) use the index.

It exposes the same tools Deep mode's agent uses (search, symbol lookup, callers and callees,
the repo map, modules, reading code) plus change impact analysis, for every repository indexed
in the web app. It reads the app's data directory directly, so the web app doesn't have to be
running, and it never writes to it: index and re-index repositories in the web app.

Run it over stdio from ``backend/``::

    python -m app.mcp_server

Searching needs the same embedding model the repositories were indexed with (Ollama running, or
the Gemini key set); the graph tools work without any model.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from app.core.errors import AppError, InvalidRepoUrl
from app.services.agent import CodeTools
from app.services.container import Services
from app.services.impact import DEFAULT_DEPTH, impact_for_repo, render_report
from app.services.registry import RepoRecord
from app.services.repo_url import parse_repo_url
from app.services.tour import build_tour, render_tour

log = logging.getLogger(__name__)

INSTRUCTIONS = """Codebase Intelligence has indexed GitHub repositories into a code search index and a knowledge graph of their functions, classes, methods and the calls between them.

Use list_repos first to see which repositories are available; pass one as `repo` (owner/name) to the other tools. With only one repository indexed, `repo` can be left out.

- An unfamiliar repository: onboarding_tour first.
- Why code is the way it is, or when and by whom it changed: code_history.
- Questions about structure: repo_map, then list_modules.
- A named function, class or method: find_symbol or read_symbol, then get_callers / get_callees.
- A concept or behaviour: search_code, then read_code on the best hits.
- "What does this change affect?": analyze_impact with a unified diff or a pull request URL.

Results cite code as path:start-end."""


class RepoLookupError(AppError):
    status_code = 404


@dataclass
class _Cached:
    key: tuple
    tools: CodeTools


class CodeIndex:
    """The MCP tools as plain methods that return text, so they can be tested without MCP."""

    def __init__(self, services: Services):
        self.services = services
        self._cache: dict[str, _Cached] = {}

    # -- repositories ------------------------------------------------------------
    def _ready(self) -> list[RepoRecord]:
        self.services.registry.refresh()
        return [r for r in self.services.registry.list() if r.status == "ready"]

    def resolve(self, repo: str | None) -> RepoRecord:
        ready = self._ready()
        if not ready:
            raise RepoLookupError(
                "No repositories are indexed yet. Index one in the Codebase Intelligence web app first."
            )
        names = ", ".join(r.full_name for r in ready)
        wanted = (repo or "").strip()
        if not wanted:
            if len(ready) == 1:
                return ready[0]
            raise RepoLookupError(f"Several repositories are indexed; pass `repo` as one of: {names}.")
        for record in ready:
            if wanted in (record.id, record.full_name) or wanted.lower() == record.full_name.lower():
                return record
        try:
            ref = parse_repo_url(wanted)
            match = next((r for r in ready if r.full_name.lower() == ref.full_name.lower()), None)
        except InvalidRepoUrl:
            by_name = [r for r in ready if r.name.lower() == wanted.lower()]
            match = by_name[0] if len(by_name) == 1 else None
        if match:
            return match
        busy = [r for r in self.services.registry.list() if r.full_name.lower() == wanted.lower()]
        if busy:
            raise RepoLookupError(f"{busy[0].full_name} isn't ready (status: {busy[0].status}).")
        raise RepoLookupError(f"'{wanted}' isn't indexed. Indexed repositories: {names}.")

    def list_repos(self) -> str:
        ready = self._ready()
        if not ready:
            return "No repositories are indexed yet. Index one in the Codebase Intelligence web app first."
        lines = []
        for r in ready:
            langs = ", ".join(lang for lang, _ in sorted(r.languages.items(), key=lambda kv: -kv[1])[:3])
            commit = f" @ {r.commit[:7]}" if r.commit else ""
            lines.append(
                f"- {r.full_name}{commit} ({r.branch or 'default branch'}): {r.file_count} files, "
                f"{r.symbol_count} symbols, {r.community_count} modules{f'; {langs}' if langs else ''}"
            )
        return "Indexed repositories:\n" + "\n".join(lines)

    # -- tools ---------------------------------------------------------------------
    def _tools(self, record: RepoRecord) -> CodeTools:
        key = (record.commit, record.indexed_at, record.chunk_count)
        cached = self._cache.get(record.id)
        if cached and cached.key == key:
            cached.tools.evidence.clear()
            return cached.tools
        if cached:  # re-indexed in the web app since we last looked
            self.services.retriever.invalidate(record.id)
        s = self.services
        tools = CodeTools(
            record.id,
            s.retriever,
            s.store,
            s.knowledge.load(record.id),
            s.graphs.load(record.id),
            history=s.histories.load(record.id) if s.histories else None,
        )
        self._cache[record.id] = _Cached(key, tools)
        return tools

    def run(self, tool: str, repo: str | None, **args) -> str:
        record = self.resolve(repo)
        if (
            tool == "search_code"
            and record.embedding_model
            and record.embedding_model != self.services.settings.embedding_id
        ):
            raise RepoLookupError(
                f"{record.full_name} was indexed with {record.embedding_model}, but this server is configured for "
                f"{self.services.settings.embedding_id}. Use the same EMBEDDING_MODEL as the web app, or re-index."
            )
        text, step = self._tools(record).run(tool, args, 0)
        return text

    def analyze_impact(
        self, repo: str | None, diff: str | None = None, pr_url: str | None = None, max_depth: int = DEFAULT_DEPTH
    ) -> str:
        record = self.resolve(repo)
        s = self.services
        report, _ = impact_for_repo(
            record.full_name,
            record.commit,
            s.knowledge.load(record.id),
            s.graphs.load(record.id),
            diff=diff,
            pr_url=pr_url,
            token=s.settings.github_token,
            max_depth=max_depth,
        )
        return f"Impact of the change on {record.full_name}:\n\n" + render_report(report, limit=60)

    def tour(self, repo: str | None) -> str:
        record = self.resolve(repo)
        tour = build_tour(self.services.knowledge.load(record.id), self.services.graphs.load(record.id))
        return f"Guided tour of {record.full_name}:\n\n" + render_tour(tour)


def build_server(index: CodeIndex):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    server = MCPServer("codebase-intelligence", instructions=INSTRUCTIONS)
    read_only = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

    def call(fn, *args, **kwargs) -> str:
        try:
            return fn(*args, **kwargs)
        except AppError as exc:
            raise ToolError(exc.message) from exc

    @server.tool(annotations=read_only)
    def list_repos() -> str:
        """List the repositories indexed in Codebase Intelligence, with their commit, size and languages."""
        return call(index.list_repos)

    @server.tool(annotations=read_only)
    def search_code(query: str, repo: str | None = None) -> str:
        """Search a repository's code and docs by meaning and by identifier names (hybrid vector + keyword
        search). Returns the best matching excerpts with file and line range. Use words likely to appear in
        the code, e.g. 'retry with backoff' or 'parse_config'."""
        return call(index.run, "search_code", repo, query=query)

    @server.tool(annotations=read_only)
    def find_symbol(name: str, repo: str | None = None) -> str:
        """Find functions, classes or methods by name (exact or partial, e.g. 'Signer.sign' or 'unsign').
        Returns where each is defined and how many callers and callees it has."""
        return call(index.run, "find_symbol", repo, name=name)

    @server.tool(annotations=read_only)
    def read_symbol(name: str, repo: str | None = None) -> str:
        """Read the source code of a function, class or method by name, with line numbers."""
        return call(index.run, "read_symbol", repo, name=name)

    @server.tool(annotations=read_only)
    def read_code(
        path: str, start_line: int | None = None, end_line: int | None = None, repo: str | None = None
    ) -> str:
        """Read lines of a file in the repository (up to 160 lines). Without a range, returns the start of the file."""
        return call(index.run, "read_code", repo, path=path, start_line=start_line, end_line=end_line)

    @server.tool(annotations=read_only)
    def get_callers(name: str, repo: str | None = None) -> str:
        """List the functions and methods that call a given function or method (from the call graph)."""
        return call(index.run, "get_callers", repo, name=name)

    @server.tool(annotations=read_only)
    def get_callees(name: str, repo: str | None = None) -> str:
        """List the functions and methods that a given function or method calls (from the call graph)."""
        return call(index.run, "get_callees", repo, name=name)

    @server.tool(annotations=read_only)
    def repo_map(repo: str | None = None) -> str:
        """The repository's most central files, ranked by PageRank over imports and calls, with their key
        classes and functions as signatures. The best first step for questions about structure."""
        return call(index.run, "repo_map", repo)

    @server.tool(annotations=read_only)
    def list_modules(repo: str | None = None) -> str:
        """List the repository's modules (clusters of related files found in the code graph) with a summary of each."""
        return call(index.run, "list_modules", repo)

    @server.tool(annotations=read_only)
    def list_files(folder: str | None = None, repo: str | None = None) -> str:
        """List indexed files, optionally only those under a folder such as 'src/app/api'."""
        return call(index.run, "list_files", repo, folder=folder)

    @server.tool(annotations=read_only)
    def code_history(
        name: str | None = None,
        path: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        repo: str | None = None,
    ) -> str:
        """Git history of code: the commits that wrote the current lines of a function, class or method (by
        name), or of a file's line range, with their messages, authors and dates. Use it to answer why code
        is the way it is, and when or by whom it changed."""
        return call(index.run, "get_history", repo, name=name, path=path, start_line=start_line, end_line=end_line)

    @server.tool(annotations=read_only)
    def onboarding_tour(repo: str | None = None) -> str:
        """An onboarding overview of a repository: the files to read first (entry points, then the most
        central files) with their key classes and functions, and the modules with what each depends on.
        A good first call in an unfamiliar codebase."""
        return call(index.tour, repo)

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=True))
    def analyze_impact(
        diff: str | None = None, pr_url: str | None = None, max_depth: int = DEFAULT_DEPTH, repo: str | None = None
    ) -> str:
        """What does a change affect? Give a unified diff (e.g. the output of `git diff`) or a GitHub pull
        request URL of the repository. Returns the functions the change touches, the code that calls them
        (up to max_depth levels of callers, 1-6), files that import changed files, the tests and modules
        involved, and a risk grade with reasons. Line numbers refer to the indexed version of the code."""
        return call(index.analyze_impact, repo, diff=diff, pr_url=pr_url, max_depth=max_depth)

    return server


def main() -> None:
    # stdout carries the MCP protocol, so logs go to stderr.
    logging.basicConfig(stream=sys.stderr, level=os.environ.get("LOG_LEVEL", "WARNING"))
    # Use the web app's data directory (backend/data) no matter where the client starts us from.
    os.environ.setdefault("DATA_DIR", str(Path(__file__).resolve().parents[1] / "data"))

    from app.core.config import Settings
    from app.services.container import build_services

    services = build_services(Settings())
    build_server(CodeIndex(services)).run("stdio")


if __name__ == "__main__":
    main()
