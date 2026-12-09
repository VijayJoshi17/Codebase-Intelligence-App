"""Change impact analysis: what does a diff or pull request affect?

1. Parse a unified diff into per-file changes, keeping line numbers of the *old* side, because
   the index describes the code before the change.
2. Map each changed line to the innermost function, method or class that contains it.
3. Walk the call graph upwards (callers, callers of callers...) to find the code that depends on
   what changed, and the import graph to find files that import a changed file.
4. Collect the tests and modules that are touched, and grade the risk.

Everything here is graph work on the existing index, so it needs no LLM and runs in milliseconds.
``explain_prompt`` builds the prompt for an optional plain-language explanation.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field

import httpx

from app.core.errors import AppError
from app.services.graph import Graph
from app.services.knowledge_graph import KnowledgeGraph, Symbol
from app.services.vector_store import VectorStore

MAX_DIFF_BYTES = 2_000_000
DEFAULT_DEPTH = 3
MAX_IMPACTED = 200

_TEST_PATH_RE = re.compile(
    r"(^|/)_?(tests?|__tests__|testdata|spec|specs)/|(^|/)test_[^/]*$|(^|/)conftest\.py$|[._-](test|spec)\.\w+$",
    re.I,
)
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_PR_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100})/pull/(?P<number>\d{1,9})(?:/[^\s]*)?/?$",
    re.I,
)


class InvalidDiff(AppError):
    status_code = 422


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH_RE.search(path))


# ---------------------------------------------------------------------------
# Diff parsing
# ---------------------------------------------------------------------------


@dataclass
class FileChange:
    path: str  # path after the change (or before, for a deleted file)
    old_path: str | None  # path in the indexed code; None for a new file
    status: str = "modified"  # modified | added | deleted | renamed
    removed_lines: list[int] = field(default_factory=list)  # old-side line numbers that were removed or edited
    insertions: list[tuple[int, bool]] = field(default_factory=list)  # (old line inserted before, indented?)
    added: int = 0
    removed: int = 0
    binary: bool = False


def _strip_prefix(path: str) -> str | None:
    path = path.strip().split("\t")[0]
    if path == "/dev/null":
        return None
    if path.startswith('"') and path.endswith('"'):
        path = path[1:-1]
    return path[2:] if path[:2] in ("a/", "b/") else path


def parse_diff(text: str) -> list[FileChange]:
    """Parse a unified diff (``git diff`` / GitHub ``.diff`` format) into file changes."""
    if len(text.encode()) > MAX_DIFF_BYTES:
        raise InvalidDiff("The diff is larger than 2 MB. Analyse a smaller change.")
    changes: list[FileChange] = []
    current: FileChange | None = None
    old_line = 0
    in_hunk = False
    old_left = new_left = 0  # lines of the current hunk still to come, from its @@ header

    def start(path: str | None, old: str | None) -> FileChange:
        change = FileChange(path=path or old or "", old_path=old)
        changes.append(change)
        return change

    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            parts = re.match(r"diff --git (\"?a/.+?\"?) (\"?b/.+\"?)$", raw)
            old = _strip_prefix(parts.group(1)) if parts else None
            new = _strip_prefix(parts.group(2)) if parts else None
            current = start(new, old)
            in_hunk = False
            continue
        if raw.startswith("--- ") and not in_hunk:
            old = _strip_prefix(raw[4:])
            if (
                current is None
                or current.added
                or current.removed
                or (current.old_path and old and current.old_path != old)
            ):
                current = start(None, old)
            current.old_path = old
            if old is None:
                current.status = "added"
            continue
        if raw.startswith("+++ ") and not in_hunk and current is not None:
            new = _strip_prefix(raw[4:])
            if new is None:
                current.status = "deleted"
                current.path = current.old_path or current.path
            else:
                current.path = new
                if current.old_path and current.old_path != new and current.status == "modified":
                    current.status = "renamed"
            continue
        if current is None:
            continue
        if raw.startswith("new file mode"):
            current.status, current.old_path = "added", None
        elif raw.startswith("deleted file mode"):
            current.status = "deleted"
        elif raw.startswith("rename from "):
            current.old_path, current.status = raw[len("rename from ") :], "renamed"
        elif raw.startswith("rename to "):
            current.path = raw[len("rename to ") :]
        elif raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
            current.binary = True
        elif m := _HUNK_RE.match(raw):
            old_line = int(m.group(1))
            old_left = int(m.group(2)) if m.group(2) is not None else 1
            new_left = int(m.group(4)) if m.group(4) is not None else 1
            in_hunk = old_left > 0 or new_left > 0
        elif raw.startswith("\\"):
            continue
        elif in_hunk and raw.startswith("+"):
            current.added += 1
            current.insertions.append((old_line, raw[1:2] in (" ", "\t")))
            new_left -= 1
        elif in_hunk and raw.startswith("-"):
            current.removed += 1
            current.removed_lines.append(old_line)
            old_line += 1
            old_left -= 1
        elif in_hunk and (raw.startswith(" ") or raw == ""):
            old_line += 1
            old_left -= 1
            new_left -= 1
        else:
            in_hunk = False
        if in_hunk and old_left <= 0 and new_left <= 0:
            in_hunk = False

    changes = [c for c in changes if c.path or c.old_path]
    if not changes:
        raise InvalidDiff("That doesn't look like a unified diff. Paste the output of `git diff` or a PR's .diff.")
    return changes


# ---------------------------------------------------------------------------
# GitHub pull requests
# ---------------------------------------------------------------------------


@dataclass
class PullRequest:
    owner: str
    repo: str
    number: int
    title: str = ""
    base_sha: str | None = None
    head_sha: str | None = None
    url: str = ""

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


def parse_pr_url(url: str) -> PullRequest:
    match = _PR_URL_RE.match((url or "").strip())
    if not match:
        raise InvalidDiff("Expected a pull request URL like https://github.com/owner/repo/pull/123")
    pr = PullRequest(match["owner"], match["repo"].removesuffix(".git"), int(match["number"]))
    pr.url = f"https://github.com/{pr.full_name}/pull/{pr.number}"
    return pr


def fetch_pull_request(
    url: str, token: str | None = None, client: httpx.Client | None = None
) -> tuple[PullRequest, str]:
    """Fetch a PR's metadata and diff from the GitHub API."""
    pr = parse_pr_url(url)
    api = f"https://api.github.com/repos/{pr.owner}/{pr.repo}/pulls/{pr.number}"
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    own = client is None
    client = client or httpx.Client(timeout=20.0, follow_redirects=True)
    try:
        meta = client.get(api, headers=headers)
        if meta.status_code == 404:
            hint = "" if token else " If the repository is private, set GITHUB_TOKEN on the server."
            raise InvalidDiff(f"Couldn't find pull request #{pr.number} in {pr.full_name}.{hint}")
        if meta.status_code in (403, 429):
            raise InvalidDiff(
                "GitHub's API rate limit was hit. Set GITHUB_TOKEN on the server, or paste the diff instead."
            )
        meta.raise_for_status()
        data = meta.json()
        pr.title = data.get("title") or ""
        pr.base_sha = (data.get("base") or {}).get("sha")
        pr.head_sha = (data.get("head") or {}).get("sha")
        diff = client.get(api, headers={**headers, "Accept": "application/vnd.github.diff"})
        diff.raise_for_status()
        if len(diff.content) > MAX_DIFF_BYTES:
            raise InvalidDiff("This pull request's diff is larger than 2 MB.")
        return pr, diff.text
    except httpx.HTTPError as exc:
        raise InvalidDiff(f"Couldn't fetch the pull request from GitHub: {exc}") from exc
    finally:
        if own:
            client.close()


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


@dataclass
class ChangedSymbol:
    symbol: Symbol
    lines_changed: int
    callers: int
    removed: bool = False  # the whole file was deleted


@dataclass
class ImpactedSymbol:
    symbol: Symbol
    depth: int  # 1 = calls a changed symbol directly
    via: Symbol  # the symbol it calls on the path to the change


@dataclass
class FileReport:
    change: FileChange
    indexed: bool
    symbols: list[ChangedSymbol] = field(default_factory=list)
    module: str | None = None


@dataclass
class ImpactReport:
    files: list[FileReport]
    changed: list[ChangedSymbol]
    impacted: list[ImpactedSymbol]
    dependent_files: list[str]  # files that import a changed file
    tests: list[str]  # test files that exercise the change (call it or import it)
    modules: list[str]  # titles of modules touched by the change or its callers
    risk: str  # low | medium | high
    risk_reasons: list[str]
    truncated: bool = False
    pull_request: PullRequest | None = None
    stale_index: bool = False  # the PR is based on a different commit than the one indexed

    def to_dict(self) -> dict:
        def sym(s: Symbol) -> dict:
            return {
                "qualname": s.qualname,
                "kind": s.kind,
                "path": s.path,
                "start": s.start_line,
                "end": s.end_line,
                "signature": s.signature,
            }

        pr = self.pull_request
        return {
            "files": [
                {
                    "path": f.change.path,
                    "old_path": f.change.old_path,
                    "status": f.change.status,
                    "added": f.change.added,
                    "removed": f.change.removed,
                    "indexed": f.indexed,
                    "module": f.module,
                    "symbols": [c.symbol.qualname for c in f.symbols],
                }
                for f in self.files
            ],
            "changed": [
                {**sym(c.symbol), "lines_changed": c.lines_changed, "callers": c.callers, "removed": c.removed}
                for c in self.changed
            ],
            "impacted": [
                {**sym(i.symbol), "depth": i.depth, "via": i.via.qualname, "test": is_test_path(i.symbol.path)}
                for i in self.impacted
            ],
            "dependent_files": self.dependent_files,
            "tests": self.tests,
            "modules": self.modules,
            "risk": self.risk,
            "risk_reasons": self.risk_reasons,
            "truncated": self.truncated,
            "pull_request": (
                {
                    "number": pr.number,
                    "title": pr.title,
                    "url": pr.url,
                    "base_sha": pr.base_sha,
                    "head_sha": pr.head_sha,
                }
                if pr
                else None
            ),
            "stale_index": self.stale_index,
        }


def _innermost(symbols: list[Symbol]) -> Symbol:
    return min(symbols, key=lambda s: (s.end_line - s.start_line, -s.start_line))


def _changed_symbols(kg: KnowledgeGraph, path: str, change: FileChange) -> dict[str, int]:
    """Symbol id -> number of changed lines inside it (innermost symbol per line).

    An edited line shows up in a diff as one removal and one addition, so a symbol's count is the
    larger of the two rather than their sum.
    """
    removed: dict[str, int] = {}
    added: dict[str, int] = {}
    symbols = kg.symbols_of(path)
    for line in change.removed_lines:
        inside = [s for s in symbols if s.start_line <= line <= s.end_line]
        if inside:
            sid = _innermost(inside).id
            removed[sid] = removed.get(sid, 0) + 1
    for before, indented in change.insertions:
        # A line inserted before old line N is inside a symbol that spans N (closing brace, next
        # statement), or, when the new line is indented, the symbol that ends just above it.
        inside = [s for s in symbols if s.start_line < before <= s.end_line]
        if not inside and indented:
            inside = [s for s in symbols if s.start_line <= before - 1 <= s.end_line]
        if inside:
            sid = _innermost(inside).id
            added[sid] = added.get(sid, 0) + 1
    return {sid: max(removed.get(sid, 0), added.get(sid, 0)) for sid in {*removed, *added}}


def analyze_impact(
    kg: KnowledgeGraph | None,
    graph: Graph,
    changes: list[FileChange],
    max_depth: int = DEFAULT_DEPTH,
    max_impacted: int = MAX_IMPACTED,
) -> ImpactReport:
    kg = kg or KnowledgeGraph()
    files: list[FileReport] = []
    changed: dict[str, ChangedSymbol] = {}
    changed_paths: list[str] = []

    for change in changes:
        old = change.old_path
        indexed = bool(old) and (old in graph or bool(kg.symbols_of(old)))
        report = FileReport(change, indexed)
        if indexed and old:
            changed_paths.append(old)
            community = kg.community_of(old)
            report.module = community.title if community else None
            if change.status == "deleted":
                counts = {s.id: s.end_line - s.start_line + 1 for s in kg.symbols_of(old)}
            else:
                counts = _changed_symbols(kg, old, change)
            for sid, n in sorted(counts.items(), key=lambda kv: kg.symbols[kv[0]].start_line):
                entry = ChangedSymbol(kg.symbols[sid], n, len(kg.callers(sid)), removed=change.status == "deleted")
                changed[sid] = entry
                report.symbols.append(entry)
        files.append(report)

    # Callers, callers of callers... breadth-first, so each symbol keeps its shortest distance.
    impacted: dict[str, ImpactedSymbol] = {}
    queue = deque((sid, 0) for sid in changed)
    truncated = False
    while queue:
        sid, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for caller in kg.callers(sid):
            if caller in changed or caller in impacted:
                continue
            if len(impacted) >= max_impacted:
                truncated = True
                break
            impacted[caller] = ImpactedSymbol(kg.symbols[caller], depth + 1, kg.symbols[sid])
            queue.append((caller, depth + 1))

    # Files that import a changed file, even where no call was resolved.
    dependents: list[str] = []
    for path in changed_paths:
        for importer in graph.get(path, {}).get("imported_by", []):
            if importer not in changed_paths and importer not in dependents:
                dependents.append(importer)

    impacted_list = sorted(
        impacted.values(), key=lambda i: (i.depth, is_test_path(i.symbol.path), i.symbol.path, i.symbol.start_line)
    )
    tests = sorted(
        {i.symbol.path for i in impacted_list if is_test_path(i.symbol.path)}
        | {p for p in dependents if is_test_path(p)}
        | {p for p in changed_paths if is_test_path(p)}
    )

    module_titles: list[str] = []
    for path in [*changed_paths, *(i.symbol.path for i in impacted_list), *dependents]:
        community = kg.community_of(path)
        if community and community.title not in module_titles:
            module_titles.append(community.title)

    risk, reasons = _grade(changed, impacted_list, dependents, module_titles, tests, files)
    return ImpactReport(
        files=files,
        changed=list(changed.values()),
        impacted=impacted_list,
        dependent_files=dependents,
        tests=tests,
        modules=module_titles,
        risk=risk,
        risk_reasons=reasons,
        truncated=truncated,
    )


def _grade(changed, impacted, dependents, modules, tests, files) -> tuple[str, list[str]]:
    """A rough, explainable grade, not a prediction: how far the change reaches and how well it's covered."""
    source_impacted = [i for i in impacted if not is_test_path(i.symbol.path)]
    direct = [i for i in source_impacted if i.depth == 1]
    removed_with_callers = [c for c in changed.values() if c.removed and c.callers]
    reasons = []
    score = 0
    if source_impacted:
        reasons.append(
            f"{len(source_impacted)} function{'s' if len(source_impacted) != 1 else ''} outside tests depend on the change"
            f" ({len(direct)} call{'s' if len(direct) == 1 else ''} it directly)"
        )
        score += 2 if len(source_impacted) >= 15 else 1 if len(source_impacted) >= 4 else 0
    if len(modules) >= 2:
        reasons.append(f"it reaches {len(modules)} modules")
        score += 2 if len(modules) >= 4 else 1
    if removed_with_callers:
        reasons.append(
            f"{len(removed_with_callers)} deleted symbol{'s are' if len(removed_with_callers) != 1 else ' is'} still called"
        )
        score += 2
    if len(dependents) >= 5:
        reasons.append(f"{len(dependents)} files import a changed file")
        score += 1
    touched_source = any(f.indexed and not is_test_path(f.change.old_path or "") for f in files)
    if touched_source and not tests:
        reasons.append("no tests call or import the changed code")
        score += 1
    elif tests:
        reasons.append(f"{len(tests)} test file{'s cover' if len(tests) != 1 else ' covers'} it")
    if not changed and not dependents:
        reasons.append("no indexed function or file depends on the changed lines")
    risk = "high" if score >= 4 else "medium" if score >= 2 else "low"
    return risk, reasons


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_report(report: ImpactReport, limit: int = 40) -> str:
    """A compact text version, for MCP clients and for the explanation prompt."""
    out = []
    pr = report.pull_request
    if pr:
        out.append(f"Pull request #{pr.number}: {pr.title} ({pr.url})")
    if report.stale_index:
        out.append("Note: the index was built from a different commit than this change's base; line numbers may drift.")
    out.append(f"Risk: {report.risk.upper()} ({'; '.join(report.risk_reasons) or 'no dependents found'})")
    out.append("\nChanged files:")
    for f in report.files:
        c = f.change
        tag = "" if f.indexed else " (not in the index)" if c.status != "added" else ""
        rename = f" (from {c.old_path})" if c.status == "renamed" else ""
        out.append(
            f"- {c.path}{rename} [{c.status}, +{c.added}/-{c.removed}]{tag}{f' — module: {f.module}' if f.module else ''}"
        )
    if report.changed:
        out.append("\nChanged functions, methods and classes:")
        for c in report.changed[:limit]:
            s = c.symbol
            state = "deleted" if c.removed else f"{c.lines_changed} line{'s' if c.lines_changed != 1 else ''} changed"
            out.append(
                f"- {s.qualname} ({s.kind}) {s.path}:{s.start_line}-{s.end_line} — {state}, {c.callers} caller{'s' if c.callers != 1 else ''}"
            )
    if report.impacted:
        out.append("\nCode that depends on it (callers, by distance):")
        for i in report.impacted[:limit]:
            s = i.symbol
            test = " [test]" if is_test_path(s.path) else ""
            out.append(
                f"- depth {i.depth}: {s.qualname} {s.path}:{s.start_line}-{s.end_line} → calls {i.via.qualname}{test}"
            )
        if len(report.impacted) > limit:
            out.append(f"- ... and {len(report.impacted) - limit} more")
    if report.dependent_files:
        out.append("\nFiles that import a changed file:")
        out.extend(f"- {p}" for p in report.dependent_files[:limit])
    out.append("\nTests that exercise it:" if report.tests else "\nTests that exercise it: none found")
    out.extend(f"- {p}" for p in report.tests[:limit])
    if report.modules:
        out.append(f"\nModules touched: {', '.join(report.modules)}")
    if report.truncated:
        out.append(f"\n(Stopped after {MAX_IMPACTED} dependents.)")
    return "\n".join(out)


EXPLAIN_SYSTEM = """You review code changes. You are given a diff, the code of the functions it changes, the code that calls them (found in the repository's call graph), and an impact report.

Write a short review in Markdown with these sections:
## What changed
## What it affects
## What could break
## What to test

Be specific and concrete: name functions and explain how callers depend on the changed behaviour. Cite code as `path/to/file.ext:START-END` using the line numbers given. Only state what the code shown supports; say so when something can't be determined from it. Don't repeat the impact report verbatim."""


def _excerpt(store: VectorStore, repo_id: str, sym: Symbol, max_lines: int = 40) -> str:
    chunks = store.all_chunks(repo_id, path=sym.path)
    lines = []
    for chunk in chunks:
        for offset, line in enumerate(chunk.text.splitlines()):
            n = chunk.start_line + offset
            if sym.start_line <= n <= min(sym.end_line, sym.start_line + max_lines - 1):
                lines.append(f"{n:>5}  {line}")
    return "\n".join(dict.fromkeys(lines))


def explain_prompt(
    store: VectorStore, repo_id: str, repo_name: str, report: ImpactReport, diff: str, max_diff_chars: int = 12_000
) -> str:
    parts = [f'Repository: "{repo_name}"', "", "## Impact report", render_report(report, limit=25), ""]
    trimmed = diff if len(diff) <= max_diff_chars else diff[:max_diff_chars] + "\n... (diff truncated)"
    parts += ["## Diff", "```diff", trimmed, "```", ""]
    if report.changed:
        parts.append("## Changed code (before the change)")
        for c in report.changed[:6]:
            s = c.symbol
            parts += [
                f"### {s.qualname} — {s.path}:{s.start_line}-{s.end_line}",
                "```",
                _excerpt(store, repo_id, s),
                "```",
            ]
    direct = [i for i in report.impacted if i.depth == 1][:8]
    if direct:
        parts.append("## Direct callers")
        for i in direct:
            s = i.symbol
            parts += [
                f"### {s.qualname} (calls {i.via.qualname}) — {s.path}:{s.start_line}-{s.end_line}",
                "```",
                _excerpt(store, repo_id, s, 30),
                "```",
            ]
    parts.append("\nReview this change.")
    return "\n".join(parts)


def impact_for_repo(
    repo_name: str,
    indexed_commit: str | None,
    kg: KnowledgeGraph | None,
    graph: Graph,
    diff: str | None = None,
    pr_url: str | None = None,
    token: str | None = None,
    max_depth: int = DEFAULT_DEPTH,
    fetch=fetch_pull_request,
) -> tuple[ImpactReport, str]:
    """Analyse a pasted diff or a pull request of ``repo_name``. Returns the report and the diff text."""
    pr = None
    if pr_url:
        wanted = parse_pr_url(pr_url)
        if wanted.full_name.lower() != repo_name.lower():
            raise InvalidDiff(f"That pull request is for {wanted.full_name}, but this repository is {repo_name}.")
        pr, diff = fetch(pr_url, token)
    if not diff or not diff.strip():
        raise InvalidDiff("Paste a diff or a pull request URL.")
    report = analyze_impact(kg, graph, parse_diff(diff), max_depth=max(1, min(max_depth, 6)))
    report.pull_request = pr
    if pr and pr.base_sha and indexed_commit and not pr.base_sha.startswith(indexed_commit[:7]):
        report.stale_index = True
    return report, diff
