"""LLM provider abstraction: Gemini, Ollama (local) and any OpenAI-compatible chat API.

The rest of the app depends only on the ``Embedder`` / ``Generator`` protocols, so tests can
inject fakes and providers can be swapped without touching the pipeline.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol, TypeVar

from app.core.config import Settings
from app.core.errors import AppError, ConfigurationError, RateLimited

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


def with_retries(
    fn: Callable[[], T], *, attempts: int = 5, base_delay: float = 1.5, retry_rate_limits: bool = True
) -> T:
    """Retry transient failures (rate limits, 5xx, network) with jittered exponential backoff.

    ``retry_rate_limits=False`` re-raises 429s at once, for callers that handle them better
    (switching model, or honouring Retry-After).
    """
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except (AppError, ToolsUnsupported):
            raise  # configuration problems (missing key, model not pulled) won't fix themselves
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many types
            code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            if code == 429 and not retry_rate_limits:
                raise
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


class _HTTPStatusError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


# Pause before one more round when every model is rate-limited and the API gave no Retry-After.
SHORT_RATE_LIMIT_WAIT = 2.0
# Default fallback on OpenRouter: routes each request to any currently available free model.
OPENROUTER_FREE_ROUTER = "openrouter/free"


class _RateLimitedResponse(_HTTPStatusError):
    def __init__(self, model: str, message: str, retry_after: float | None):
        super().__init__(429, message)
        self.model = model
        self.retry_after = retry_after


def _retry_after_seconds(response, now: float | None = None) -> float | None:
    """Seconds until the API accepts requests again, from ``Retry-After`` or OpenRouter's
    ``X-RateLimit-Reset`` (a Unix timestamp in milliseconds), if either is present."""
    header = response.headers.get("retry-after")
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            from email.utils import parsedate_to_datetime

            try:
                return max(0.0, parsedate_to_datetime(header).timestamp() - (now or time.time()))
            except (TypeError, ValueError):
                pass
    reset = response.headers.get("x-ratelimit-reset")
    if reset:
        try:
            value = float(reset)
            if value < 1e9:  # seconds from now
                return max(0.0, value)
            value = value / 1000 if value > 1e11 else value  # Unix time in milliseconds or seconds
            return max(0.0, value - (now or time.time()))
        except ValueError:
            pass
    return None


class OpenAICompatibleProvider:
    """Chat through an OpenAI-compatible API (OpenRouter, Groq, Cerebras, LM Studio, ...).

    These services rarely offer embeddings, so embedding is delegated to the local Ollama server.
    That keeps the vector space the same as LLM_PROVIDER=ollama: switching between the two
    doesn't need a re-index.
    """

    def __init__(self, settings: Settings, transport=None, embedder: OllamaProvider | None = None):
        self.settings = settings
        self._transport = transport
        self.embedder = embedder or OllamaProvider(settings, transport=transport)

    @cached_property
    def client(self):
        import httpx

        headers = {"Authorization": f"Bearer {self.settings.openai_api_key or ''}"}
        timeout = httpx.Timeout(self.settings.openai_timeout, connect=10.0)
        return httpx.Client(
            base_url=self.settings.openai_base_url, headers=headers, timeout=timeout, transport=self._transport
        )

    @property
    def _host(self) -> str:
        return self.settings.openai_base_url.split("//")[-1].split("/")[0]

    # -- status ------------------------------------------------------------
    def status(self) -> ProviderStatus:
        if not self.settings.openai_api_key:
            return ProviderStatus(False, "Set OPENAI_API_KEY (for OpenRouter, a key from openrouter.ai/keys).")
        try:
            installed = self.embedder.installed_models()
        except ConfigurationError as exc:
            return ProviderStatus(False, f"Embeddings run on Ollama. {exc.message}")
        if self.settings.embedding_model not in installed:
            return ProviderStatus(False, f"Embeddings run on Ollama. Run: ollama pull {self.settings.embedding_model}")
        return ProviderStatus(True)

    # -- embeddings (local) --------------------------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed_query(text)

    # -- generation --------------------------------------------------------
    def _error(self, response, model: str | None = None) -> Exception:
        try:
            body = response.json()
            message = (body.get("error") or {}).get("message") if isinstance(body, dict) else None
        except ValueError:
            message = None
        message = message or response.text[:300]
        model = model or self.settings.generation_model
        if response.status_code in (401, 403):
            return ConfigurationError(f"{self._host} rejected the API key ({response.status_code}): {message}")
        if response.status_code == 404:
            return ConfigurationError(f"{self._host} has no model '{model}': {message}")
        if response.status_code == 429:
            return _RateLimitedResponse(
                model, f"{self._host} rate-limited {model}: {message}", _retry_after_seconds(response)
            )
        return _HTTPStatusError(response.status_code, f"{self._host} error {response.status_code}: {message}")

    def _timeout(self) -> AppError:
        return AppError(f"{self._host} took longer than {self.settings.openai_timeout}s to answer.")

    def _models(self) -> list[str]:
        fallbacks = self.settings.openai_fallback_models
        if fallbacks == ["none"]:
            fallbacks = []
        elif not fallbacks and "openrouter.ai" in self.settings.openai_base_url:
            # OpenRouter's free router picks whichever free model is available, so it's a fallback
            # that can't cost money. OPENAI_FALLBACK_MODELS=none turns it off.
            fallbacks = [OPENROUTER_FREE_ROUTER]
        return list(dict.fromkeys([self.settings.generation_model, *fallbacks]))

    def _with_fallbacks(self, attempt: Callable[[str], T]) -> T:
        """Run ``attempt(model)`` with the main model, moving to the fallback models on a rate limit.

        Server and network errors are retried briefly on the same model first; a rate limit moves
        on at once, since retrying a rate-limited model just waits. If every model is rate-limited,
        try the list once more after the API's Retry-After (if it's at most ``RATE_LIMIT_MAX_WAIT``)
        or a short pause (if it gave none); otherwise raise ``RateLimited`` so the user sees why
        instead of waiting through a long silent backoff.
        """
        models = self._models()
        waited = False
        while True:
            limited: list[_RateLimitedResponse] = []
            failure: Exception | None = None
            for index, model in enumerate(models):
                try:
                    result = with_retries(lambda m=model: attempt(m), attempts=3, retry_rate_limits=False)
                    if index:
                        log.info("Answered with fallback model %s", model)
                    return result
                except _RateLimitedResponse as exc:
                    log.warning("%s; trying the next model", exc)
                    limited.append(exc)
                except _HTTPStatusError as exc:
                    if index == len(models) - 1:
                        raise
                    log.warning("%s; trying the next model", exc)
                    failure = exc
            if not limited:
                raise failure or AppError(f"{self._host} could not answer.")
            waits = [e.retry_after for e in limited if e.retry_after is not None]
            soonest = min(waits) if waits else None
            # Wait once: as long as the API asked if that's short, or briefly when it didn't say
            # (free models often return momentary 429s).
            pause = SHORT_RATE_LIMIT_WAIT if soonest is None else soonest
            if not waited and pause <= self.settings.rate_limit_max_wait:
                log.warning("All models are rate-limited; waiting %.1fs before one more try", pause)
                time.sleep(pause + 0.25)
                waited = True
                continue
            names = ", ".join(e.model for e in limited)
            when = f"Try again in about {math.ceil(soonest)} s" if soonest is not None else "Try again shortly"
            hint = "" if len(models) > 1 else ", or add fallback models with OPENAI_FALLBACK_MODELS"
            raise RateLimited(f"{self._host} is rate-limiting {names}. {when}{hint}.", soonest)

    def stream(self, system: str, history: list[ChatTurn], prompt: str) -> Iterator[str]:
        import httpx

        messages = [{"role": "system", "content": system}]
        messages += [{"role": t.role, "content": t.content} for t in history]
        messages.append({"role": "user", "content": prompt})
        payload = {"messages": messages, "stream": True, "temperature": 0.2}

        def open_stream(model: str):
            request = self.client.build_request("POST", "/chat/completions", json={"model": model, **payload})
            response = self.client.send(request, stream=True)
            if response.status_code >= 400:
                response.read()
                response.close()
                raise self._error(response, model)
            return response

        try:
            response = self._with_fallbacks(open_stream)
        except httpx.TimeoutException as exc:
            raise self._timeout() from exc
        try:
            for line in response.iter_lines():
                if not line.startswith("data:"):
                    continue  # blank lines and ": keep-alive" comments
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise AppError(f"{self._host} error: {event['error'].get('message', event['error'])}")
                for choice in event.get("choices") or []:
                    content = (choice.get("delta") or {}).get("content")
                    if content:
                        yield content
        except httpx.TimeoutException as exc:
            raise self._timeout() from exc
        finally:
            response.close()

    def chat_tools(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentReply:
        import httpx

        payload = {
            "messages": _openai_tool_messages(system, messages),
            "tools": [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ],
            "temperature": 0.1,
        }

        def call(model: str):
            response = self.client.post("/chat/completions", json={"model": model, **payload})
            if response.status_code >= 400:
                if response.status_code in (400, 404) and "tool" in response.text.lower():
                    raise ToolsUnsupported(model)
                raise self._error(response, model)
            return response.json()

        try:
            data = self._with_fallbacks(call)
        except httpx.TimeoutException as exc:
            raise self._timeout() from exc
        if data.get("error"):
            raise AppError(f"{self._host} error: {data['error'].get('message', data['error'])}")
        message = ((data.get("choices") or [{}])[0]).get("message") or {}
        calls = []
        for i, call_ in enumerate(message.get("tool_calls") or []):
            fn = call_.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {}
            calls.append(ToolCall(id=call_.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))
        return AgentReply(text=message.get("content") or "", tool_calls=calls)


def _openai_tool_messages(system: str, messages: list[AgentMessage]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        if m.role == "assistant":
            entry: dict = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                entry["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in m.tool_calls
                ]
            out.append(entry)
        elif m.role == "tool":
            out.append({"role": "tool", "content": m.content, "tool_call_id": m.tool_call_id or ""})
        else:
            out.append({"role": "user", "content": m.content})
    return out


def build_provider(settings: Settings) -> GeminiProvider | OllamaProvider | OpenAICompatibleProvider:
    if settings.provider == "gemini":
        return GeminiProvider(settings)
    if settings.provider == "openai":
        return OpenAICompatibleProvider(settings)
    return OllamaProvider(settings)
