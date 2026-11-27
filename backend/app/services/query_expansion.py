"""Query expansion: guess the identifiers the answering code is likely to contain.

Questions and code often use different words. "Where are the default retry settings defined?"
is answered by ``const defaultRetryOptions = {...}``; "where are shortcut methods like ky.get
created?" by a loop over ``requestMethods`` in ``createInstance``. Neither keyword nor vector
search bridges that well. Before searching, the model lists likely identifiers, file names and
code terms (it doesn't answer the question), and those are searched together with the question.

This is the code-search form of query expansion / HyDE (Gao et al., 2022,
https://arxiv.org/abs/2212.10496): it costs one short model call per question, so it is opt-in
(``EXPAND_QUERIES``).
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict

from app.services.llm import Generator

log = logging.getLogger(__name__)

EXPAND_SYSTEM = """You help search a code repository. Given a question about the code, list the identifiers and terms that the code answering it is most likely to contain: function, class, method, variable and constant names in the naming style the language would use (for example defaultRetryOptions, DEFAULT_TIMEOUT, parse_config, RequestHandler), likely file or folder names, and short technical keywords.

Rules:
- Do not answer the question.
- Include several plausible variants of a name when unsure.
- Reply with one line of at most 20 space-separated terms and nothing else."""

MAX_TERMS = 20
_TOKEN_RE = re.compile(r"[A-Za-z_$][\w$./-]*")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CACHE_SIZE = 256


def _looks_like_identifier(token: str) -> bool:
    return "_" in token or "." in token or any(c.isupper() for c in token[1:])


# Small models sometimes echo the instructions ("function class method variable names..."); plain
# words from the prompt are dropped unless they look like identifiers.
_PROMPT_WORDS = {w.lower() for w in re.findall(r"[A-Za-z]+", EXPAND_SYSTEM)} | {"question", "answer", "terms"}
_NOT_TERMS = {"e.g", "i.e", "etc"}


def parse_terms(reply: str) -> str:
    """Identifier-like terms from the model's reply, de-duplicated, at most ``MAX_TERMS``."""
    text = _THINK_RE.sub(" ", reply)
    seen: dict[str, None] = {}
    for token in _TOKEN_RE.findall(text):
        token = token.strip("./-")
        if len(token) < 2 or token.lower() in _NOT_TERMS:
            continue
        if token.lower() in _PROMPT_WORDS and not _looks_like_identifier(token):
            continue
        if token.lower() not in {t.lower() for t in seen}:
            seen[token] = None
        if len(seen) >= MAX_TERMS:
            break
    return " ".join(seen)


class QueryExpander:
    """Expands questions with likely code terms, caching results (Fast mode and the agent share them)."""

    def __init__(self, generator: Generator, repo_label: str = ""):
        self.generator = generator
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    def expand(self, question: str, language_hint: str = "") -> str:
        key = f"{language_hint}\x00{question}"
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        prompt = f"Question: {question}"
        if language_hint:
            prompt = f"The repository is mostly {language_hint}.\n{prompt}"
        try:
            terms = parse_terms("".join(self.generator.stream(EXPAND_SYSTEM, [], prompt)))
        except Exception as exc:  # noqa: BLE001 - expansion is an optimisation; never block a search
            log.warning("Query expansion failed (%s); searching with the question only", exc)
            return ""
        with self._lock:
            self._cache[key] = terms
            if len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
        return terms
