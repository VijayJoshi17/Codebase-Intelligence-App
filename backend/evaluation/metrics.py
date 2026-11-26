"""Scoring functions. All are pure so they can be unit-tested without models."""

from __future__ import annotations

import re

_CITATION_RE = re.compile(r"`([\w@~.+/-]+\.\w+)(?::(\d+)(?:\s*[-–]\s*(\d+))?)?`")


def ranked_files(paths: list[str]) -> list[str]:
    """Distinct files in first-seen order (the ranking a reader would see)."""
    return list(dict.fromkeys(paths))


def _matches(found: str, expected: str) -> bool:
    return found == expected or found.endswith("/" + expected) or expected.endswith("/" + found)


def file_recall(found: list[str], expected: list[str]) -> float:
    """Share of expected files that appear anywhere in ``found``."""
    if not expected:
        return 1.0
    return sum(any(_matches(f, e) for f in found) for e in expected) / len(expected)


def hit_at_k(found: list[str], expected: list[str], k: int) -> float:
    """1.0 if any expected file is among the first ``k`` distinct files, else 0.0."""
    top = ranked_files(found)[:k]
    return 1.0 if any(_matches(f, e) for f in top for e in expected) else 0.0


def reciprocal_rank(found: list[str], expected: list[str]) -> float:
    """1/rank of the first expected file among the distinct files (0 if none)."""
    for rank, path in enumerate(ranked_files(found), 1):
        if any(_matches(path, e) for e in expected):
            return 1.0 / rank
    return 0.0


def extract_citations(answer: str) -> list[tuple[str, int, int]]:
    """``path:start-end`` citations written in backticks, as the prompts ask for.

    A bare ``path`` (smaller models often leave out the lines) is returned with lines ``0, 0``.
    """
    out = []
    for path, start, end in _CITATION_RE.findall(answer):
        if not start:
            out.append((path, 0, 0))
            continue
        a, b = int(start), int(end or start)
        out.append((path, min(a, b), max(a, b)))
    return out


def citation_check(citations: list[tuple[str, int, int]], file_lengths: dict[str, int]) -> tuple[list[str], int]:
    """Resolve cited paths against the repository.

    Returns the cited repository files and the number of invalid citations (a file that
    doesn't exist, or a line range past the end of the file). A bare path counts as a citation
    when it names a repository file; otherwise it is just a mention (`setup.cfg`, `x.y`) and is
    ignored rather than counted as invalid.
    """
    cited, invalid = [], 0
    for path, start, end in citations:
        match = next((p for p in file_lengths if _matches(p, path)), None)
        if start == 0 and match is None:
            continue
        if match is None or end > file_lengths[match]:
            invalid += 1
        if match:
            cited.append(match)
    return ranked_files(cited), invalid


def keyword_coverage(answer: str, must_mention: list[str]) -> float:
    if not must_mention:
        return 1.0
    lowered = answer.lower()
    return sum(term.lower() in lowered for term in must_mention) / len(must_mention)


def mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None
