"""Runs datasets against the app's retrieval and answer pipelines, in-process.

Systems, from simplest to most capable:

* ``vector``   embeddings only (the original app's approach)
* ``hybrid``   vector + BM25 keyword search fused with reciprocal-rank fusion
* ``graphrag`` hybrid + GraphRAG local/global search + import neighbours (Fast mode's retrieval)
* ``fast``     ``graphrag`` retrieval, then one LLM answer            (needs an LLM)
* ``deep``     the agent researches with tools, then answers         (needs an LLM)

The first three need no LLM and measure retrieval only.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from functools import partial

from app.core.config import Settings
from app.core.errors import AppError, ConfigurationError
from app.services.cloning import cloned_repo
from app.services.container import Services, build_services
from app.services.generation import stream_answer
from app.services.llm import OllamaProvider, OpenAICompatibleProvider, build_provider
from app.services.repo_url import parse_repo_url
from evaluation import metrics
from evaluation.dataset import Dataset, Question
from evaluation.judge import Judge

RETRIEVAL_SYSTEMS = ("vector", "hybrid", "graphrag")
ANSWER_SYSTEMS = ("fast", "deep")
ALL_SYSTEMS = RETRIEVAL_SYSTEMS + ANSWER_SYSTEMS
HIT_K = 5


@dataclass
class Result:
    dataset: str
    question_id: str
    category: str
    system: str
    files: list[str]
    n_chunks: int
    recall: float
    hit_at_5: float
    mrr: float
    latency_s: float
    answer: str | None = None
    cited_files: list[str] | None = None
    citation_recall: float | None = None
    invalid_citations: int | None = None
    keyword_coverage: float | None = None
    judge_score: float | None = None  # 0, 0.5 or 1
    judge_reason: str | None = None
    steps: int | None = None
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def generation_status(settings: Settings) -> tuple[bool, str | None]:
    """Whether the chat model is usable (embeddings may come from elsewhere)."""
    provider = build_provider(settings)
    if isinstance(provider, OllamaProvider):
        try:
            installed = provider.installed_models()
        except ConfigurationError as exc:
            return False, exc.message
        if settings.generation_model not in installed:
            return (
                False,
                f"Ollama model '{settings.generation_model}' is not installed (ollama pull {settings.generation_model})",
            )
        return True, None
    if isinstance(provider, OpenAICompatibleProvider):
        # Its status() also checks the Ollama embedding model, which --embedder minilm doesn't need.
        if not settings.openai_api_key:
            return False, "Set OPENAI_API_KEY (for OpenRouter, a key from openrouter.ai/keys)."
        return True, None
    status = provider.status()
    return status.ready, status.message


class BenchmarkRunner:
    def __init__(
        self,
        services: Services,
        judge: Judge | None = None,
        log: Callable[[str], None] = print,
        clone: Callable = cloned_repo,
    ):
        self.services = services
        self.clone = clone
        self.settings = services.settings
        self.judge = judge
        self.log = log

    # ------------------------------------------------------------------
    def prepare(self, dataset: Dataset, reindex: bool = False) -> str:
        """Index the dataset's repository at its pinned revision (reused when already indexed)."""
        ref = parse_repo_url(dataset.repo)
        self.services.indexer.clone = partial(self.clone, revision=dataset.revision)
        started = time.perf_counter()
        record = self.services.indexer.submit(ref.web_url, force=reindex, wait=True)
        if record.status != "ready":
            raise AppError(f"Indexing {dataset.repo}@{dataset.revision} failed: {record.message}")
        elapsed = time.perf_counter() - started
        self.log(
            f"[{dataset.name}] {dataset.repo}@{dataset.revision}: {record.file_count} files, {record.chunk_count} chunks, "
            f"{record.symbol_count} symbols, {record.community_count} modules ({elapsed:.1f}s)"
        )
        return record.id

    def _file_lengths(self, repo_id: str) -> dict[str, int]:
        lengths: dict[str, int] = {}
        for chunk in self.services.store.all_chunks(repo_id):
            lengths[chunk.path] = max(lengths.get(chunk.path, 0), chunk.end_line)
        return lengths

    # ------------------------------------------------------------------
    def run(
        self, dataset: Dataset, systems: list[str], limit: int | None = None, reindex: bool = False
    ) -> list[Result]:
        repo_id = self.prepare(dataset, reindex)
        lengths = self._file_lengths(repo_id)
        questions = dataset.questions[:limit] if limit else dataset.questions
        results = []
        for i, question in enumerate(questions, 1):
            for system in systems:
                result = self._run_one(dataset, repo_id, question, system, lengths)
                results.append(result)
                extra = f" judge={result.judge_score}" if result.judge_score is not None else ""
                err = f" ERROR {result.error}" if result.error else ""
                self.log(
                    f"  [{i}/{len(questions)}] {question.id} {system:<8} recall={result.recall:.2f} "
                    f"mrr={result.mrr:.2f}{extra} {result.latency_s:.1f}s{err}"
                )
        return results

    def _run_one(self, dataset: Dataset, repo_id: str, q: Question, system: str, lengths: dict[str, int]) -> Result:
        s = self.services
        started = time.perf_counter()
        answer: str | None = None
        steps: int | None = None
        error: str | None = None
        paths: list[str] = []
        try:
            if system == "vector":
                hits = s.store.query(repo_id, s.embedder.embed_query(q.question), self.settings.top_k)
                paths = [c.path for c, _ in hits]
            elif system == "hybrid":
                paths = [r.chunk.path for r in s.retriever.search(repo_id, q.question, self.settings.top_k)]
            elif system == "graphrag":
                paths = [r.chunk.path for r in s.retriever.retrieve(repo_id, q.question).chunks]
            elif system == "fast":
                retrieval = s.retriever.retrieve(repo_id, q.question)
                paths = [r.chunk.path for r in retrieval.chunks]
                graph = s.graphs.load(repo_id)
                answer = "".join(stream_answer(s.generator, dataset.repo, q.question, retrieval, graph, [], 0))
            elif system == "deep":
                kg = s.knowledge.load(repo_id)
                tokens, steps = [], 0
                for event in s.agent.run(repo_id, dataset.repo, q.question, [], kg, s.graphs.load(repo_id)):
                    if event["type"] == "step":
                        steps += 1
                    elif event["type"] == "sources":
                        paths = [r.chunk.path for r in event["retrieval"].chunks]
                    elif event["type"] == "token":
                        tokens.append(event["text"])
                answer = "".join(tokens)
            else:
                raise ValueError(f"Unknown system {system!r}")
        except Exception as exc:  # noqa: BLE001 - record the failure and keep going
            error = f"{type(exc).__name__}: {exc}"[:300]
        latency = time.perf_counter() - started

        result = Result(
            dataset=dataset.name,
            question_id=q.id,
            category=q.category,
            system=system,
            files=metrics.ranked_files(paths),
            n_chunks=len(paths),
            recall=metrics.file_recall(paths, q.expected_files),
            hit_at_5=metrics.hit_at_k(paths, q.expected_files, HIT_K),
            mrr=metrics.reciprocal_rank(paths, q.expected_files),
            latency_s=round(latency, 3),
            answer=answer,
            steps=steps,
            error=error,
        )
        if answer is not None:
            cited, invalid = metrics.citation_check(metrics.extract_citations(answer), lengths)
            result.cited_files = cited
            result.invalid_citations = invalid
            result.citation_recall = metrics.file_recall(cited, q.expected_files)
            result.keyword_coverage = metrics.keyword_coverage(answer, q.must_mention)
            if self.judge and not error:
                verdict = self.judge.grade(q.question, q.reference, answer)
                result.judge_score = verdict.normalised
                result.judge_reason = verdict.reason
        return result


def build_benchmark_services(settings: Settings, embedder: str, with_llm: bool) -> Services:
    """Services for a benchmark run, isolated in their own data directory."""
    custom_embedder = None
    if embedder == "minilm":
        from evaluation.embedders import MiniLMEmbedder

        custom_embedder = MiniLMEmbedder()
        settings = replace(settings, embedding_model_override=MiniLMEmbedder.model_name)
    if not with_llm:
        settings = replace(settings, graph_summary_limit=0)  # no LLM: structural module summaries only
    return build_services(settings, embedder=custom_embedder)
