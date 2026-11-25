"""LLM provider abstraction with a Gemini implementation.

The rest of the app depends only on the ``Embedder`` / ``Generator`` protocols, so tests can
inject fakes and a different provider can be added without touching the pipeline.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Protocol, TypeVar

from app.core.config import Settings
from app.core.errors import ConfigurationError

log = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class Generator(Protocol):
    def stream(self, system: str, history: list[ChatTurn], prompt: str) -> Iterator[str]: ...


def with_retries(fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 1.5) -> T:
    """Retry transient failures (rate limits, 5xx, network) with jittered exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            retryable = code is None or code == 429 or (isinstance(code, int) and code >= 500)
            if attempt == attempts or not retryable:
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1)
            log.warning("LLM call failed (%s), retrying in %.1fs [%d/%d]", exc, delay, attempt, attempts)
            time.sleep(delay)
    raise AssertionError("unreachable")


class GeminiProvider:
    def __init__(self, settings: Settings):
        self.settings = settings

    @cached_property
    def client(self):
        if not self.settings.gemini_api_key:
            raise ConfigurationError("GEMINI_API_KEY is not set. Add it to backend/.env and restart the server.")
        from google import genai

        return genai.Client(api_key=self.settings.gemini_api_key)

    # -- embeddings --------------------------------------------------------
    def _embed(self, contents: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.settings.embedding_dimensions,
        )
        response = with_retries(
            lambda: self.client.models.embed_content(
                model=self.settings.embedding_model, contents=contents, config=config
            )
        )
        return [list(e.values) for e in response.embeddings]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    # -- generation --------------------------------------------------------
    def stream(self, system: str, history: list[ChatTurn], prompt: str) -> Iterator[str]:
        from google.genai import types

        contents = [
            types.Content(role="model" if turn.role == "assistant" else "user", parts=[types.Part(text=turn.content)])
            for turn in history
        ]
        contents.append(types.Content(role="user", parts=[types.Part(text=prompt)]))
        config = types.GenerateContentConfig(system_instruction=system, temperature=0.2)

        stream = with_retries(
            lambda: self.client.models.generate_content_stream(
                model=self.settings.generation_model, contents=contents, config=config
            )
        )
        for event in stream:
            if event.text:
                yield event.text
