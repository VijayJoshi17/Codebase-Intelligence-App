"""Question sets: each pins a repository to a tag and lists questions with ground truth."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DATASETS_DIR = Path(__file__).parent / "datasets"
CATEGORIES = ("locate", "explain", "trace", "architecture")


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    question: str
    expected_files: list[str]
    reference: str
    must_mention: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Dataset:
    name: str
    repo: str
    revision: str
    questions: list[Question]
    language: str = ""
    description: str = ""


def load_dataset(path: str | Path) -> Dataset:
    data = json.loads(Path(path).read_text())
    questions = []
    seen = set()
    for raw in data["questions"]:
        q = Question(
            id=raw["id"],
            category=raw["category"],
            question=raw["question"],
            expected_files=list(raw["expected_files"]),
            reference=raw["reference"],
            must_mention=list(raw.get("must_mention", [])),
        )
        if q.id in seen:
            raise ValueError(f"Duplicate question id {q.id} in {path}")
        if q.category not in CATEGORIES:
            raise ValueError(f"{q.id}: unknown category {q.category!r} (expected one of {CATEGORIES})")
        if not q.expected_files:
            raise ValueError(f"{q.id}: expected_files is empty")
        seen.add(q.id)
        questions.append(q)
    return Dataset(
        name=data["name"],
        repo=data["repo"],
        revision=data["revision"],
        questions=questions,
        language=data.get("language", ""),
        description=data.get("description", ""),
    )


def available_datasets() -> dict[str, Path]:
    return {p.stem: p for p in sorted(DATASETS_DIR.glob("*.json"))}


def resolve_datasets(names: str | None) -> list[Dataset]:
    """``names`` is a comma-separated list of dataset names or JSON paths; empty means all."""
    known = available_datasets()
    if not names or names == "all":
        return [load_dataset(p) for p in known.values()]
    datasets = []
    for name in (n.strip() for n in names.split(",") if n.strip()):
        if name in known:
            datasets.append(load_dataset(known[name]))
        elif Path(name).is_file():
            datasets.append(load_dataset(name))
        else:
            raise SystemExit(f"Unknown dataset {name!r}. Available: {', '.join(known)}")
    return datasets
