"""Kinds of files that retrieval and the repo map treat differently: tests, docs, examples, types."""

from __future__ import annotations

import re

# Tests and docs repeat the vocabulary of the code they describe, so they tend to crowd out the
# source that actually answers a question. They are down-weighted unless the question asks for them.
# Folder names may carry a leading underscore (chi's `_examples/`, Go tools skip `_dirs`), and Go
# keeps fixtures in `testdata/`.
_SECONDARY_PATH_RE = re.compile(
    r"(^|/)_?(tests?|__tests__|testdata|spec|specs|test-d|docs?|examples?)/"
    r"|(^|/)test_[^/]*$|[._-](test|spec)\.\w+$|\.(md|rst|txt)$",
    re.I,
)
_WANTS_SECONDARY_RE = re.compile(
    r"\b(tests?|testing|spec|specs|docs?|documentation|readme|examples?|changelog)\b", re.I
)

# Type definitions repeat the names and doc comments of the options they declare, so for "how does X
# work" questions they outrank the code that implements X.
_TYPE_PATH_RE = re.compile(r"(^|/)(types?|typings|@types|interfaces)/|\.d\.[cm]?ts$|\.pyi$|(^|/)types\.\w+$", re.I)
_WANTS_TYPES_RE = re.compile(
    r"\b(types?|typed|typing|typescript types|interfaces?|signatures?|declared|declarations?)\b", re.I
)


def is_secondary_path(path: str) -> bool:
    """Tests, documentation and examples, as opposed to the source code itself."""
    return bool(_SECONDARY_PATH_RE.search(path))


def is_type_path(path: str) -> bool:
    """Type-definition files: ``types/`` folders, ``*.d.ts`` and ``*.pyi`` stubs, ``types.ts``."""
    return bool(_TYPE_PATH_RE.search(path))


def path_weight(path: str, question: str, secondary: float, types: float) -> float:
    """Score multiplier for a chunk's file, given what the question asks about."""
    weight = 1.0
    if secondary != 1.0 and is_secondary_path(path) and not _WANTS_SECONDARY_RE.search(question):
        weight *= secondary
    if types != 1.0 and is_type_path(path) and not _WANTS_TYPES_RE.search(question):
        weight *= types
    return weight
