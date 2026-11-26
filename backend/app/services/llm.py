"""LLM provider abstraction with Gemini (cloud) and Ollama (local) implementations.

The rest of the app depends only on the ``Embedder`` / ``Generator`` protocols, so tests can
inject fakes and providers can be swapped without touching the pipeline.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol, TypeVar

from app.core.config import Settings
from app.core.errors import AppError, ConfigurationError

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


# -- tool calling (used by the Deep / agentic mode) --------------------------------


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON Schema for the arguments object


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class AgentMessage:
    role: str  # user | assistant | tool
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str | None = None  # for role == "tool"
    tool_call_id: str | None = None


@dataclass(frozen=True)
class AgentReply:
    text: str
    tool_calls: list[ToolCall]


class ToolsUnsupported(Exception):
    """The configured model can't do native tool calling; the agent falls back to a JSON protocol."""


class ToolCaller(Protocol):
    def chat_tools(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentReply: ...


@dataclass(frozen=True)
class ProviderStatus:
    ready: bool
    message: str | None = None


def with_retries(fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 1.5) -> T:
    """Retry transient failures (rate limits, 5xx, network) with jittered exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except AppError:
            raise  # configuration problems (missing key, model not pulled) won't fix themselves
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

    def status(self) -> ProviderStatus:
        if not self.settings.gemini_api_key:
            return ProviderStatus(
                False,
                "GEMINI_API_KEY is not set. Add it to backend/.env, or use local models with LLM_PROVIDER=ollama.",
            )
        return ProviderStatus(True)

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

    def chat_tools(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentReply:
        from google.genai import types

        contents: list = []
        for m in messages:
            if m.role == "tool":
                part = types.Part.from_function_response(name=m.tool_name or "tool", response={"result": m.content})
                # Consecutive tool results belong in one turn.
                if (
                    contents
                    and contents[-1].role == "user"
                    and getattr(contents[-1].parts[0], "function_response", None)
                ):
                    contents[-1].parts.append(part)
                else:
                    contents.append(types.Content(role="user", parts=[part]))
            elif m.role == "assistant":
                parts = [types.Part(text=m.content)] if m.content else []
                parts += [
                    types.Part(function_call=types.FunctionCall(name=c.name, args=c.arguments, id=c.id))
                    for c in m.tool_calls
                ]
                contents.append(types.Content(role="model", parts=parts or [types.Part(text="")]))
            else:
                contents.append(types.Content(role="user", parts=[types.Part(text=m.content)]))

        declarations = [
            types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters)
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.1,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = with_retries(
            lambda: self.client.models.generate_content(
                model=self.settings.generation_model, contents=contents, config=config
            )
        )
        calls = [
            ToolCall(id=fc.id or f"call_{i}", name=fc.name, arguments=dict(fc.args or {}))
            for i, fc in enumerate(response.function_calls or [])
        ]
        parts = response.candidates[0].content.parts if response.candidates and response.candidates[0].content else []
        text = "".join(p.text for p in (parts or []) if getattr(p, "text", None))
        return AgentReply(text=text, tool_calls=calls)


# ---------------------------------------------------------------------------
# Ollama (local models)
# ---------------------------------------------------------------------------

# Some embedding models are trained with task prefixes and retrieve noticeably better with them.
_EMBED_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
    "snowflake-arctic-embed": ("", "Represent this sentence for searching relevant passages: "),
}


class _OllamaHTTPError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class OllamaProvider:
    """Talks to a local Ollama server (https://ollama.com) over its HTTP API."""

    def __init__(self, settings: Settings, transport=None):
        self.settings = settings
        self._transport = transport  # injectable for tests

    @cached_property
    def client(self):
        import httpx

        timeout = httpx.Timeout(self.settings.ollama_timeout, connect=5.0)
        return httpx.Client(base_url=self.settings.ollama_base_url, timeout=timeout, transport=self._transport)

    # -- helpers -----------------------------------------------------------
    def _prefixes(self) -> tuple[str, str]:
        base = self.settings.embedding_model.split(":")[0].split("/")[-1]
        return _EMBED_PREFIXES.get(base, ("", ""))

    def _unreachable(self) -> ConfigurationError:
        return ConfigurationError(
            f"Cannot reach Ollama at {self.settings.ollama_base_url}. "
            "Install it from https://ollama.com and make sure it is running (`ollama serve`)."
        )

    def _raise_for_status(self, response, model: str) -> None:
        if response.status_code < 400:
            return
        try:
            message = response.json().get("error", response.text)
        except ValueError:
            message = response.text
        if response.status_code == 404 or "not found" in str(message).lower():
            raise ConfigurationError(f"Ollama model '{model}' is not installed. Run: ollama pull {model}")
        raise _OllamaHTTPError(response.status_code, f"Ollama error {response.status_code}: {message}")

    def _post(self, path: str, payload: dict, model: str) -> dict:
        import httpx

        try:
            response = self.client.post(path, json=payload)
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        self._raise_for_status(response, model)
        return response.json()

    # -- status ------------------------------------------------------------
    def installed_models(self) -> set[str]:
        import httpx

        try:
            response = self.client.get("/api/tags", timeout=3.0)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise self._unreachable() from exc
        names = set()
        for item in response.json().get("models", []):
            name = item.get("name") or item.get("model") or ""
            names.add(name)
            if name.endswith(":latest"):
                names.add(name[: -len(":latest")])
        return names

    def status(self) -> ProviderStatus:
        try:
            installed = self.installed_models()
        except ConfigurationError as exc:
            return ProviderStatus(False, exc.message)
        wanted = [self.settings.generation_model, self.settings.embedding_model]
        missing = [m for m in dict.fromkeys(wanted) if m not in installed]
        if missing:
            commands = " && ".join(f"ollama pull {m}" for m in missing)
            return ProviderStatus(False, f"Ollama is running but these models are missing. Run: {commands}")
        return ProviderStatus(True)

    # -- embeddings --------------------------------------------------------
    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = self.settings.embedding_model
        payload = {"model": model, "input": texts, "keep_alive": self.settings.ollama_keep_alive}
        data = with_retries(lambda: self._post("/api/embed", payload, model), attempts=3)
        embeddings = data.get("embeddings") or []
        if len(embeddings) != len(texts):
            raise AppError(f"Ollama returned {len(embeddings)} embeddings for {len(texts)} inputs.")
        return embeddings

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = self._prefixes()[0]
        return self._embed([prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self._prefixes()[1] + text])[0]

    # -- generation --------------------------------------------------------
    def _add_think(self, payload: dict) -> None:
        if self.settings.ollama_think in ("true", "false"):
            payload["think"] = self.settings.ollama_think == "true"

    def stream(self, system: str, history: list[ChatTurn], prompt: str) -> Iterator[str]:
        import httpx

        model = self.settings.generation_model
        messages = [{"role": "system", "content": system}]
        messages += [{"role": t.role, "content": t.content} for t in history]
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {"temperature": 0.2, "num_ctx": self.settings.ollama_num_ctx},
        }
        self._add_think(payload)
        try:
            with self.client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code >= 400:
                    response.read()
                    self._raise_for_status(response, model)
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event.get("error"):
                        raise AppError(f"Ollama error: {event['error']}")
                    content = (event.get("message") or {}).get("content")
                    if content:
                        yield content
                    if event.get("done"):
                        break
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        except httpx.ReadTimeout as exc:
            raise AppError(
                f"Ollama took longer than {self.settings.ollama_timeout}s to answer. "
                "Try a smaller model or raise OLLAMA_TIMEOUT."
            ) from exc

    def chat_tools(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentReply:
        import httpx

        model = self.settings.generation_model
        payload = {
            "model": model,
            "messages": _ollama_tool_messages(system, messages),
            "tools": [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ],
            "stream": False,
            "keep_alive": self.settings.ollama_keep_alive,
            "options": {"temperature": 0.1, "num_ctx": self.settings.ollama_num_ctx},
        }
        self._add_think(payload)
        try:
            response = self.client.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        except httpx.ReadTimeout as exc:
            raise AppError(f"Ollama took longer than {self.settings.ollama_timeout}s to answer.") from exc
        if response.status_code >= 400 and "does not support tools" in response.text:
            raise ToolsUnsupported(model)
        self._raise_for_status(response, model)
        message = response.json().get("message") or {}
        calls = []
        for i, call in enumerate(message.get("tool_calls") or []):
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls.append(ToolCall(id=call.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))
        return AgentReply(text=message.get("content") or "", tool_calls=calls)


def _ollama_tool_messages(system: str, messages: list[AgentMessage]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "assistant":
            entry: dict = {"role": "assistant", "content": m.content}
            if m.tool_calls:
                entry["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls]
            out.append(entry)
        elif m.role == "tool":
            out.append({"role": "tool", "content": m.content, "tool_name": m.tool_name})
        else:
            out.append({"role": "user", "content": m.content})
    return out


def build_provider(settings: Settings) -> GeminiProvider | OllamaProvider:
    return GeminiProvider(settings) if settings.provider == "gemini" else OllamaProvider(settings)
