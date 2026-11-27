"""Aggregates results into a Markdown report (plus the raw JSON)."""

from __future__ import annotations

from collections import defaultdict

from evaluation.dataset import CATEGORIES
from evaluation.metrics import mean
from evaluation.runner import ALL_SYSTEMS, Result

SYSTEM_NOTES = {
    "vector": "embeddings only",
    "hybrid": "vector + keyword (BM25)",
    "graphrag": "hybrid + GraphRAG (Fast mode retrieval)",
    "fast": "Fast mode: GraphRAG retrieval + one answer",
    "deep": "Deep mode: agent researches, then answers",
}


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.0f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:.{digits}f}"


def _ms(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s"


def _ordered(systems: set[str]) -> list[str]:
    return [s for s in ALL_SYSTEMS if s in systems]


def summarise(results: list[Result]) -> dict[str, dict]:
    by_system: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_system[r.system].append(r)
    summary = {}
    for system, rows in by_system.items():
        summary[system] = {
            "questions": len(rows),
            "recall": mean([r.recall for r in rows]),
            "hit_at_5": mean([r.hit_at_5 for r in rows]),
            "mrr": mean([r.mrr for r in rows]),
            "chunks": mean([float(r.n_chunks) for r in rows]),
            "latency_s": mean([r.latency_s for r in rows]),
            "judge": mean([r.judge_score for r in rows]),
            "keywords": mean([r.keyword_coverage for r in rows]),
            "citation_recall": mean([r.citation_recall for r in rows]),
            "invalid_citations": sum(r.invalid_citations or 0 for r in rows) if rows[0].answer is not None else None,
            "steps": mean([float(r.steps) for r in rows if r.steps is not None]),
            "errors": sum(1 for r in rows if r.error),
        }
    return summary


def render_markdown(results: list[Result], meta: dict) -> str:
    systems = _ordered({r.system for r in results})
    summary = summarise(results)
    datasets = sorted({r.dataset for r in results})
    revisions = meta.get("revisions", {})
    dataset_list = ", ".join(f"{d} ({revisions.get(d, '')})" for d in datasets)
    lines = [
        "# Benchmark report",
        "",
        f"- **Date:** {meta.get('date', '')}",
        f"- **App commit:** `{meta.get('commit', 'unknown')}`",
        f"- **Datasets:** {dataset_list}",
        f"- **Questions:** {len({(r.dataset, r.question_id) for r in results})}",
        f"- **Embeddings:** {meta.get('embedder', '')}",
        f"- **Reranker:** {meta.get('reranker', 'none')}",
        f"- **Query expansion:** {meta.get('expansion', 'off')}",
        f"- **Chat model:** {meta.get('generator', 'none (retrieval only)')}",
        f"- **Judge:** {meta.get('judge', 'none')}",
        "",
        "## Retrieval",
        "",
        "Did the system find the files that answer the question? *File recall*: share of expected files found. "
        "*Hit@5*: an expected file is among the first 5 distinct files. *MRR*: 1/rank of the first expected file.",
        "",
        "| System | What it is | File recall | Hit@5 | MRR | Chunks | Latency |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in systems:
        row = summary[s]
        lines.append(
            f"| `{s}` | {SYSTEM_NOTES.get(s, '')} | {_pct(row['recall'])} | {_pct(row['hit_at_5'])} | {_num(row['mrr'])} "
            f"| {_num(row['chunks'], 1)} | {_ms(row['latency_s'])} |"
        )

    answer_systems = [s for s in systems if summary[s]["keywords"] is not None]
    if answer_systems:
        lines += [
            "",
            "## Answers",
            "",
            "*Judge*: LLM grade against the reference answer (100% correct, 50% partly correct, 0% wrong). "
            "*Key terms*: share of must-mention terms present. *Cited expected files*: share of expected files the answer cites (with or without line numbers). "
            "*Invalid citations*: citations to a missing file or past the end of a file.",
            "",
            "| System | Judge | Key terms | Cited expected files | Invalid citations | Tool steps | Latency |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in answer_systems:
            row = summary[s]
            lines.append(
                f"| `{s}` | {_pct(row['judge'])} | {_pct(row['keywords'])} | {_pct(row['citation_recall'])} "
                f"| {row['invalid_citations'] if row['invalid_citations'] is not None else '–'} | {_num(row['steps'], 1)} "
                f"| {_num(row['latency_s'], 1)}s |"
            )

    # Per dataset and per category: file recall.
    lines += ["", "## File recall by dataset", "", "| Dataset | " + " | ".join(f"`{s}`" for s in systems) + " |"]
    lines.append("| --- | " + " | ".join("---:" for _ in systems) + " |")
    for d in datasets:
        cells = [_pct(mean([r.recall for r in results if r.dataset == d and r.system == s])) for s in systems]
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    lines += ["", "## File recall by question type", "", "| Type | " + " | ".join(f"`{s}`" for s in systems) + " |"]
    lines.append("| --- | " + " | ".join("---:" for _ in systems) + " |")
    for c in CATEGORIES:
        if not any(r.category == c for r in results):
            continue
        cells = [_pct(mean([r.recall for r in results if r.category == c and r.system == s])) for s in systems]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")

    # Misses: where the best retrieval found none of the expected files.
    misses = [r for r in results if r.recall == 0]
    lines += ["", "## Misses", ""]
    if not misses:
        lines.append("Every system found at least one expected file for every question.")
    else:
        lines.append("Questions where a system found none of the expected files:")
        lines.append("")
        lines.append("| Question | System | Found instead (top 3) |")
        lines.append("| --- | --- | --- |")
        for r in sorted(misses, key=lambda r: (r.dataset, r.question_id, ALL_SYSTEMS.index(r.system))):
            found = ", ".join(f"`{f}`" for f in r.files[:3]) or "nothing"
            lines.append(f"| {r.question_id} | `{r.system}` | {found} |")

    errors = [r for r in results if r.error]
    if errors:
        lines += ["", "## Errors", ""]
        lines += [f"- {r.question_id} `{r.system}`: {r.error}" for r in errors]
    lines.append("")
    return "\n".join(lines)
