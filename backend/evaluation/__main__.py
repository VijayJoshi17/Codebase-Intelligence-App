"""Command line entry point: ``python -m evaluation`` (run from ``backend/``)."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from app.core.config import get_settings
from evaluation.dataset import resolve_datasets
from evaluation.judge import Judge
from evaluation.report import render_markdown, summarise
from evaluation.runner import (
    ALL_SYSTEMS,
    ANSWER_SYSTEMS,
    RETRIEVAL_SYSTEMS,
    BenchmarkRunner,
    build_benchmark_services,
    generation_status,
)

HERE = Path(__file__).parent


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=HERE, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation",
        description="Benchmark retrieval and answer quality on pinned open-source repositories.",
    )
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset names or JSON paths (default: all)")
    parser.add_argument(
        "--systems",
        default=",".join(ALL_SYSTEMS),
        help=f"Comma-separated systems to run (default: all). Retrieval only: {','.join(RETRIEVAL_SYSTEMS)}; with an LLM: {','.join(ANSWER_SYSTEMS)}",
    )
    parser.add_argument(
        "--retrieval-only", action="store_true", help=f"Shortcut for --systems {','.join(RETRIEVAL_SYSTEMS)}"
    )
    parser.add_argument(
        "--embedder",
        choices=["provider", "minilm"],
        default="provider",
        help="provider: the configured Ollama/Gemini embedding model (default). minilm: Chroma's small local ONNX model, no Ollama needed",
    )
    parser.add_argument("--no-judge", action="store_true", help="Skip LLM grading of answers")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions of each dataset")
    parser.add_argument(
        "--reindex", action="store_true", help="Re-index the benchmark repositories even if already indexed"
    )
    parser.add_argument(
        "--data-dir",
        default=str(HERE / ".data"),
        help="Where benchmark indexes are kept (separate from the app's data)",
    )
    parser.add_argument("--out", default=str(HERE / "reports"), help="Directory for the Markdown and JSON reports")
    args = parser.parse_args(argv)

    logging.getLogger().setLevel(logging.WARNING)
    systems = (
        list(RETRIEVAL_SYSTEMS) if args.retrieval_only else [s.strip() for s in args.systems.split(",") if s.strip()]
    )
    unknown = [s for s in systems if s not in ALL_SYSTEMS]
    if unknown:
        parser.error(f"unknown systems: {', '.join(unknown)}")

    settings = replace(get_settings(), data_dir=Path(args.data_dir).resolve())
    wants_llm = any(s in ANSWER_SYSTEMS for s in systems)
    llm_ok, llm_message = generation_status(settings) if wants_llm else (False, None)
    if wants_llm and not llm_ok:
        print(f"Chat model unavailable ({llm_message}). Running retrieval systems only.")
        systems = [s for s in systems if s in RETRIEVAL_SYSTEMS]
    if not systems:
        parser.error("nothing to run")

    services = build_benchmark_services(settings, args.embedder, with_llm=llm_ok)
    judge = Judge(services.generator) if llm_ok and not args.no_judge else None
    runner = BenchmarkRunner(services, judge)

    datasets = resolve_datasets(args.datasets)
    results = []
    try:
        for dataset in datasets:
            results += runner.run(dataset, systems, limit=args.limit, reindex=args.reindex)
    finally:
        services.indexer.shutdown()

    embedder_label = (
        "all-MiniLM-L6-v2 (local ONNX)"
        if args.embedder == "minilm"
        else f"{settings.provider}: {settings.embedding_model}"
    )
    meta = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "commit": _commit(),
        "revisions": {d.name: f"{d.repo}@{d.revision}" for d in datasets},
        "embedder": embedder_label,
        "generator": f"{settings.provider}: {settings.generation_model}" if llm_ok else "none (retrieval only)",
        "judge": f"{settings.provider}: {settings.generation_model}" if judge else "none",
        "systems": systems,
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}-{'-'.join(d.name for d in datasets)}"
    markdown = render_markdown(results, meta)
    (out / f"{stem}.md").write_text(markdown)
    (out / f"{stem}.json").write_text(
        json.dumps({"meta": meta, "summary": summarise(results), "results": [r.to_dict() for r in results]}, indent=2)
    )
    print()
    print(markdown)
    print(f"Report: {out / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
