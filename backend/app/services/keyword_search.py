"""A small in-memory BM25 index tuned for code identifiers.

Embeddings are good at concepts ("where is auth handled?") but weak at exact names
(``get_user_by_id``). BM25 over identifier-aware tokens covers that gap; results from both
are merged with reciprocal-rank fusion in :mod:`app.services.retrieval`.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "is",
    "it",
    "for",
    "on",
    "this",
    "that",
    "with",
    "how",
    "what",
    "where",
    "which",
    "does",
    "do",
    "are",
    "be",
    "by",
    "as",
    "at",
    "from",
    "can",
    "i",
    "self",
    "return",
    "def",
    "const",
    "let",
    "var",
    "function",
    "import",
    "if",
    "else",
    "new",
    "none",
}


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        lower = word.lower()
        if len(lower) > 1 and lower not in _STOPWORDS:
            tokens.append(lower)
        # Split snake_case and camelCase into their parts as well.
        parts = [p.lower() for piece in word.split("_") for p in _CAMEL_RE.findall(piece)]
        if len(parts) > 1:
            tokens.extend(p for p in parts if len(p) > 1 and p not in _STOPWORDS)
    return tokens


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.4, b: float = 0.75):
        self.ids = ids
        self.k1, self.b = k1, b
        self.doc_tf = [Counter(tokenize(t)) for t in texts]
        self.doc_len = [sum(tf.values()) for tf in self.doc_tf]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        df: Counter[str] = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        n = len(texts)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self.idf]
        if not terms or not self.ids:
            return []
        scores: list[tuple[str, float]] = []
        for doc_id, tf, length in zip(self.ids, self.doc_tf, self.doc_len, strict=True):
            score = 0.0
            for term in terms:
                freq = tf.get(term)
                if not freq:
                    continue
                norm = freq * (self.k1 + 1) / (freq + self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1)))
                score += self.idf[term] * norm
            if score > 0:
                scores.append((doc_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[:limit]
