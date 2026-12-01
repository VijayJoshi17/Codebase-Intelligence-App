"""HTTP endpoints. Thin layer: validation + mapping between services and schemas."""

from __future__ import annotations

import json
import logging
import posixpath
from collections import Counter
from collections.abc import Iterator

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse

from app.api.schemas import (
    ChatRequest,
    ChunkOut,
    FileOut,
    GraphEdge,
    GraphNode,
    GraphOut,
    GuideRequest,
    HealthOut,
    ImpactRequest,
    IndexRequest,
    ModuleOut,
    RepoOut,
    RepoUpdate,
    SourceOut,
)
from app.core.errors import AppError, ConfigurationError, InvalidSignature, RepoNotFound, RepoNotReady
from app.services.container import Services
from app.services.conversation import plan_search
from app.services.generation import stream_answer
from app.services.history import render_range, wants_history
from app.services.impact import EXPLAIN_SYSTEM, explain_prompt, impact_for_repo
from app.services.llm import ChatTurn
from app.services.registry import RepoRecord
from app.services.retrieval import Retrieval
from app.services.scanner import detect_language
from app.services.tour import GUIDE_SYSTEM, GuideCache, build_tour, guide_prompt
from app.services.updates import valid_signature

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

MAX_GRAPH_NODES = 600


def get_services(request: Request) -> Services:
    return request.app.state.services


def _out(services: Services, record: RepoRecord) -> RepoOut:
    return RepoOut.from_record(record, services.settings.embedding_id)


def _require_repo(services: Services, repo_id: str, ready: bool = True) -> RepoRecord:
    record = services.registry.get(repo_id)
    if not record:
        raise RepoNotFound(f"Repository '{repo_id}' has not been indexed.")
    # A repository being re-indexed (or whose update failed) keeps answering from its last index.
    if ready and record.status != "ready" and not record.has_index:
        raise RepoNotReady(f"Repository is not ready yet (status: {record.status}).")
    return record


# ---------------------------------------------------------------------------
# Health & repositories
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthOut)
def health(services: Services = Depends(get_services)) -> HealthOut:
    status = services.llm_status()
    return HealthOut(
        provider=services.settings.provider,
        llm_configured=status.ready,
        llm_message=status.message,
        generation_model=services.settings.generation_model,
        embedding_model=services.settings.embedding_model,
    )


@router.get("/repos", response_model=list[RepoOut])
def list_repos(services: Services = Depends(get_services)) -> list[RepoOut]:
    return [_out(services, r) for r in services.registry.list()]


@router.post("/repos", response_model=RepoOut, status_code=status.HTTP_202_ACCEPTED)
def index_repo(body: IndexRequest, services: Services = Depends(get_services)) -> RepoOut:
    status = services.llm_status()
    if not status.ready:
        raise ConfigurationError(status.message or "The language model provider is not available.")
    return _out(services, services.indexer.submit(body.url, force=body.force))


@router.get("/repos/{repo_id}", response_model=RepoOut)
def get_repo(repo_id: str, services: Services = Depends(get_services)) -> RepoOut:
    return _out(services, _require_repo(services, repo_id, ready=False))


@router.delete("/repos/{repo_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_repo(repo_id: str, services: Services = Depends(get_services)) -> None:
    _require_repo(services, repo_id, ready=False)
    services.indexer.delete(repo_id)
    GuideCache(services.settings.graph_dir).delete(repo_id)


# ---------------------------------------------------------------------------
# Exploration
# ---------------------------------------------------------------------------


@router.get("/repos/{repo_id}/files", response_model=list[FileOut])
def list_files(repo_id: str, services: Services = Depends(get_services)) -> list[FileOut]:
    _require_repo(services, repo_id)
    chunks = services.store.all_chunks(repo_id)
    counts = Counter(c.path for c in chunks)
    languages = {c.path: c.language for c in chunks}
    return [FileOut(path=p, language=languages[p], chunk_count=n) for p, n in sorted(counts.items())]


@router.get("/repos/{repo_id}/chunks", response_model=list[ChunkOut])
def list_chunks(
    repo_id: str, path: str = Query(..., min_length=1), services: Services = Depends(get_services)
) -> list[ChunkOut]:
    _require_repo(services, repo_id)
    return [ChunkOut(**c.__dict__) for c in services.store.all_chunks(repo_id, path=path)]


@router.get("/repos/{repo_id}/graph", response_model=GraphOut)
def get_graph(repo_id: str, include_isolated: bool = False, services: Services = Depends(get_services)) -> GraphOut:
    _require_repo(services, repo_id)
    graph = services.graphs.load(repo_id)
    kg = services.knowledge.load(repo_id)
    file_module = kg.file_community if kg else {}

    def degree(path: str) -> int:
        return len(graph[path]["imports"]) + len(graph[path]["imported_by"])

    paths = [p for p in graph if include_isolated or degree(p) > 0]
    paths = sorted(paths, key=degree, reverse=True)[:MAX_GRAPH_NODES]
    keep = set(paths)

    nodes = [
        GraphNode(
            id=p,
            label=posixpath.basename(p),
            language=detect_language(posixpath.basename(p)),
            directory=posixpath.dirname(p) or ".",
            imports=len(graph[p]["imports"]),
            imported_by=len(graph[p]["imported_by"]),
            module=file_module.get(p),
        )
        for p in paths
    ]
    edges = [GraphEdge(source=p, target=t) for p in paths for t in graph[p]["imports"] if t in keep]
    modules = [_module_out(c) for c in kg.communities] if kg else []
    return GraphOut(nodes=nodes, edges=edges, total_files=len(graph), modules=modules)


def _module_out(c) -> ModuleOut:
    return ModuleOut(
        id=c.id, title=c.title, summary=c.summary, files=c.files, key_symbols=c.key_symbols, generated=c.generated
    )


# ---------------------------------------------------------------------------
# Chat (streamed as newline-delimited JSON events)
# ---------------------------------------------------------------------------


def _source_url(record: RepoRecord, path: str, start: int, end: int) -> str:
    return f"{record.url}/blob/{record.commit or 'HEAD'}/{path}#L{start}-L{end}"


def _sources_event(record: RepoRecord, retrieval: Retrieval) -> str:
    sources = [
        SourceOut(
            id=r.chunk.id,
            path=r.chunk.path,
            language=r.chunk.language,
            start_line=r.chunk.start_line,
            end_line=r.chunk.end_line,
            kind=r.chunk.kind,
            symbol=r.chunk.symbol,
            match=r.match,
            similarity=round(r.similarity, 4) if r.similarity is not None else None,
            note=r.note,
            snippet=r.chunk.text,
            url=_source_url(record, r.chunk.path, r.chunk.start_line, r.chunk.end_line),
        ).model_dump()
        for r in retrieval.chunks
    ]
    modules = [_module_out(c).model_dump() for c in retrieval.communities]
    event = {"type": "sources", "sources": sources, "modules": modules}
    if retrieval.expansion:
        event["expansion"] = retrieval.expansion  # code terms searched along with the question
    return json.dumps(event) + "\n"


def _history_context(services: Services, repo_id: str, retrieval: Retrieval, max_items: int = 4) -> list[str]:
    """Who wrote the retrieved code and why, for questions about history (fast mode)."""
    history = services.histories.load(repo_id) if services.histories else None
    if not history:
        return []
    out, seen = [], set()
    for item in retrieval.chunks:
        chunk = item.chunk
        key = (chunk.path, chunk.start_line)
        if key in seen or chunk.kind == "section":  # markdown docs have no code history worth quoting
            continue
        seen.add(key)
        out.append(render_range(history, chunk.path, chunk.start_line, chunk.end_line, chunk.symbol))
        if len(out) >= max_items:
            break
    return out


@router.post("/repos/{repo_id}/chat")
def chat(repo_id: str, body: ChatRequest, services: Services = Depends(get_services)) -> StreamingResponse:
    """Streams NDJSON events, then ``done`` (or ``error``).

    * fast mode: ``sources`` (code chunks and module summaries from GraphRAG), then ``token``s.
    * deep mode: one ``step`` per tool call the agent makes, then ``sources`` (everything it read),
      then ``token``s.
    """
    record = _require_repo(services, repo_id)
    if record.embedding_model and record.embedding_model != services.settings.embedding_id:
        raise RepoNotReady(
            f"This repository was indexed with {record.embedding_model}, but the server now uses "
            f"{services.settings.embedding_id}. Re-index it to chat."
        )
    graph = services.graphs.load(repo_id)
    history = [ChatTurn(m.role, m.content) for m in body.history]
    resolved: dict[str, str] = {}

    def contextualize() -> Iterator[str]:
        """Rewrites a follow-up into a standalone question; tells the UI how it was understood."""
        settings = services.settings
        plan = plan_search(
            services.generator,
            body.question,
            history,
            settings.history_turns,
            rewrite=settings.rewrite_followups,
            expand=settings.expand_queries,
            language_hint=services.retriever.language_hint(repo_id) if history and settings.expand_queries else "",
        )
        standalone = plan.question
        resolved["question"] = standalone
        resolved["terms"] = plan.terms  # None: the retriever expands the question itself
        if standalone != body.question:
            yield json.dumps({"type": "rewrite", "question": standalone}) + "\n"

    def fast() -> Iterator[str]:
        yield from contextualize()
        standalone = resolved["question"]
        # Search with the rewrite *and* the user's own wording: the rewrite resolves "that",
        # the original keeps their exact terms. Together they retrieve better than either alone.
        query = standalone if standalone == body.question else f"{standalone}\n{body.question}"
        retrieval = services.retriever.retrieve(repo_id, query, expansion=resolved["terms"])
        if wants_history(f"{body.question}\n{standalone}"):
            retrieval.history = _history_context(services, repo_id, retrieval)
        yield _sources_event(record, retrieval)
        for token in stream_answer(
            services.generator,
            record.full_name,
            body.question,
            retrieval,
            graph,
            history,
            services.settings.history_turns,
            standalone,
        ):
            yield json.dumps({"type": "token", "text": token}) + "\n"

    def deep() -> Iterator[str]:
        yield from contextualize()
        kg = services.knowledge.load(repo_id)
        for event in services.agent.run(
            repo_id,
            record.full_name,
            body.question,
            history,
            kg,
            graph,
            standalone=resolved["question"],
            expansion=resolved["terms"],
            git_history=services.histories.load(repo_id) if services.histories else None,
        ):
            if event["type"] == "sources":
                yield _sources_event(record, event["retrieval"])
            else:
                yield json.dumps(event) + "\n"

    def events() -> Iterator[str]:
        try:
            yield from (deep() if body.mode == "deep" else fast())
        except AppError as exc:
            yield json.dumps({"type": "error", "message": exc.message}) + "\n"
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("Answer generation failed")
            yield json.dumps({"type": "error", "message": f"Answer generation failed: {exc}"[:500]}) + "\n"
            return
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})


@router.post("/repos/{repo_id}/impact")
def impact(repo_id: str, body: ImpactRequest, services: Services = Depends(get_services)) -> StreamingResponse:
    """What a change affects. Streams NDJSON: one ``impact`` event with the report, then (with
    ``explain``) the model's review as ``token`` events, then ``done`` (or ``error``).

    The report itself is graph work on the index and needs no model: the changed functions, the
    code that calls them (up to ``max_depth`` levels), files that import a changed file, the tests
    and modules involved, and a risk grade with its reasons.
    """
    record = _require_repo(services, repo_id)
    kg = services.knowledge.load(repo_id)
    graph = services.graphs.load(repo_id)
    report, diff = impact_for_repo(
        record.full_name,
        record.commit,
        kg,
        graph,
        diff=body.diff,
        pr_url=body.pr_url,
        token=services.settings.github_token,
        max_depth=body.max_depth,
    )

    def events() -> Iterator[str]:
        yield json.dumps({"type": "impact", "report": report.to_dict()}) + "\n"
        if body.explain:
            try:
                prompt = explain_prompt(services.store, repo_id, record.full_name, report, diff)
                for token in services.generator.stream(EXPLAIN_SYSTEM, [], prompt):
                    yield json.dumps({"type": "token", "text": token}) + "\n"
            except AppError as exc:
                yield json.dumps({"type": "error", "message": exc.message}) + "\n"
                return
            except Exception as exc:  # noqa: BLE001
                log.exception("Impact explanation failed")
                yield json.dumps({"type": "error", "message": f"Explanation failed: {exc}"[:500]}) + "\n"
                return
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Guided tour
# ---------------------------------------------------------------------------


@router.get("/repos/{repo_id}/tour")
def tour(repo_id: str, services: Services = Depends(get_services)) -> dict:
    """An onboarding view: the files to read first, the modules and how they depend on each other,
    and the written guide if one was generated for the indexed commit."""
    record = _require_repo(services, repo_id)
    data = build_tour(services.knowledge.load(repo_id), services.graphs.load(repo_id)).to_dict()
    data["guide"] = GuideCache(services.settings.graph_dir).get(repo_id, record.commit)
    return data


@router.post("/repos/{repo_id}/tour/guide")
def tour_guide(repo_id: str, body: GuideRequest, services: Services = Depends(get_services)) -> StreamingResponse:
    """Streams the written onboarding guide as NDJSON ``token`` events, then ``done`` (or ``error``).

    It's generated once per indexed commit and saved; ``refresh`` writes a new one.
    """
    record = _require_repo(services, repo_id)
    cache = GuideCache(services.settings.graph_dir)
    cached = None if body.refresh else cache.get(repo_id, record.commit)

    def events() -> Iterator[str]:
        if cached:
            yield json.dumps({"type": "token", "text": cached}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
            return
        parts: list[str] = []
        try:
            kg = services.knowledge.load(repo_id)
            graph = services.graphs.load(repo_id)
            prompt = guide_prompt(services.store, repo_id, record.full_name, build_tour(kg, graph), kg, graph)
            for token in services.generator.stream(GUIDE_SYSTEM, [], prompt):
                parts.append(token)
                yield json.dumps({"type": "token", "text": token}) + "\n"
        except AppError as exc:
            yield json.dumps({"type": "error", "message": exc.message}) + "\n"
            return
        except Exception as exc:  # noqa: BLE001
            log.exception("Writing the guide failed")
            yield json.dumps({"type": "error", "message": f"Writing the guide failed: {exc}"[:500]}) + "\n"
            return
        text = "".join(parts).strip()
        if text:  # only a complete guide is kept; a stopped stream never reaches here
            cache.put(repo_id, record.commit, text)
        yield json.dumps({"type": "done"}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Git history
# ---------------------------------------------------------------------------


@router.get("/repos/{repo_id}/history")
def history(
    repo_id: str,
    path: str = Query(..., min_length=1),
    start: int = Query(1, ge=1),
    end: int = Query(1_000_000, ge=1),
    services: Services = Depends(get_services),
) -> dict:
    """The commits that wrote lines ``start``-``end`` of ``path`` (most lines first), and the most
    recent commits to the file. ``available`` is false when no history was recorded."""
    record = _require_repo(services, repo_id)
    data = services.histories.load(repo_id) if services.histories else None
    if not data:
        return {"available": False, "lines": [], "recent": [], "older_lines": 0, "window": 0}

    def commit_out(c, lines: int | None = None) -> dict:
        return {
            "sha": c.sha,
            "author": c.author,
            "date": c.date,
            "subject": c.subject,
            "body": c.body,
            "url": f"{record.url}/commit/{c.sha}",
            **({"lines": lines} if lines is not None else {}),
        }

    rows = data.lines_by_commit(path, start, min(end, 1_000_000))
    return {
        "available": True,
        "window": data.window,
        "complete": data.complete,
        "lines": [commit_out(c, n) for c, n in rows if c],
        "older_lines": sum(n for c, n in rows if c is None),
        "recent": [commit_out(c) for c in data.file_commits(path, 8)],
    }


# ---------------------------------------------------------------------------
# Keeping indexes fresh
# ---------------------------------------------------------------------------


@router.patch("/repos/{repo_id}", response_model=RepoOut)
def update_repo(repo_id: str, body: RepoUpdate, services: Services = Depends(get_services)) -> RepoOut:
    """Turn automatic re-indexing on new commits on or off for one repository."""
    _require_repo(services, repo_id, ready=False)
    record = services.registry.update(repo_id, auto_update=body.auto_update)
    return RepoOut.from_record(record, services.settings.embedding_id)


@router.post("/repos/{repo_id}/check")
def check_repo(repo_id: str, services: Services = Depends(get_services)) -> dict:
    """Check GitHub for new commits now and re-index if there are any (even with auto-update off)."""
    record = _require_repo(services, repo_id, ready=False)
    if not record.has_index:
        raise RepoNotReady("Wait for the first index to finish before checking for updates.")
    if not services.updater:
        raise ConfigurationError("Updates aren't available on this server.")
    return services.updater.check(record, respect_toggle=False).to_dict()


@router.post("/webhooks/github", status_code=status.HTTP_202_ACCEPTED)
async def github_webhook(request: Request, services: Services = Depends(get_services)) -> dict:
    """Re-index on GitHub push events. Point a repository webhook (content type application/json,
    "Just the push event") here and set the same secret as GITHUB_WEBHOOK_SECRET."""
    secret = services.settings.github_webhook_secret
    if not secret:
        raise RepoNotFound("Webhooks are off. Set GITHUB_WEBHOOK_SECRET to turn them on.")
    body = await request.body()
    if not valid_signature(secret, body, request.headers.get("X-Hub-Signature-256")):
        raise InvalidSignature("The webhook signature doesn't match GITHUB_WEBHOOK_SECRET.")
    event = request.headers.get("X-GitHub-Event", "")
    if event == "ping":
        return {"status": "ok"}
    if event != "push":
        return {"status": "ignored", "reason": f"{event or 'unknown'} events aren't used"}
    try:
        payload = json.loads(body)
        full_name = payload["repository"]["full_name"]
        pushed_ref = payload.get("ref", "")
        commit = payload.get("after")
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidSignature("That isn't a GitHub push event.") from exc
    record = next((r for r in services.registry.list() if r.full_name.lower() == str(full_name).lower()), None)
    if not record or not record.has_index:
        return {"status": "ignored", "reason": f"{full_name} isn't indexed"}
    branch = record.branch
    if branch and pushed_ref != f"refs/heads/{branch}":
        return {"status": "ignored", "reason": f"the push was to {pushed_ref}, not {branch}"}
    if not commit or set(commit) == {"0"}:  # a deleted branch
        return {"status": "ignored", "reason": "no new commit"}
    result = services.updater.update_to(record, commit) if services.updater else None
    if not result:
        return {"status": "ignored", "reason": "updates aren't available"}
    return {"status": "reindexing" if result.reason == "updated" else "ignored", "reason": result.reason}
