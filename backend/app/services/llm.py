"""LLM provider abstraction with Gemini (cloud), OpenRouter (cloud) and Ollama (local) implementations.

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
        except (AppError, ToolsUnsupported):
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

    def status(self, *, check_generation: bool = True) -> ProviderStatus:
        try:
            installed = self.installed_models()
        except ConfigurationError as exc:
            return ProviderStatus(False, exc.message)
        wanted = [self.settings.generation_model] if check_generation else []
        wanted.append(self.settings.embedding_model)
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


# ---------------------------------------------------------------------------
# OpenRouter (cloud generation, free models; embeddings via local Ollama)
# ---------------------------------------------------------------------------


class _OpenRouterHTTPError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def _openrouter_error_message(payload) -> str:
    error = payload.get("error") if isinstance(payload, dict) else payload
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


class OpenRouterProvider:
    """Answers with OpenRouter's OpenAI-compatible API (https://openrouter.ai/docs).

    The default model, ``openrouter/free``, routes each request to a free model that supports
    what the request needs (tool calling in Deep mode). Embeddings come from local Ollama,
    since OpenRouter has no free embedding models.
    """

    def __init__(self, settings: Settings, transport=None, embedder: OllamaProvider | None = None):
        self.settings = settings
        self._transport = transport  # injectable for tests
        self.embedder = embedder or OllamaProvider(settings)

    @cached_property
    def client(self):
        import httpx

        timeout = httpx.Timeout(self.settings.openrouter_timeout, connect=10.0)
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key or ''}",
            "X-Title": "Codebase Intelligence",  # optional attribution header
        }
        return httpx.Client(
            base_url=self.settings.openrouter_base_url, timeout=timeout, headers=headers, transport=self._transport
        )

    # -- status ------------------------------------------------------------
    def status(self) -> ProviderStatus:
        if not self.settings.openrouter_api_key:
            return ProviderStatus(
                False,
                "OPENROUTER_API_KEY is not set. Create a free key at https://openrouter.ai/keys "
                "and add it to backend/.env.",
            )
        embed_status = self.embedder.status(check_generation=False)
        if not embed_status.ready:
            return ProviderStatus(False, f"Embeddings use local Ollama. {embed_status.message}")
        return ProviderStatus(True)

    # -- embeddings (delegated to Ollama) ----------------------------------
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embedder.embed_query(text)

    # -- helpers -----------------------------------------------------------
    def _payload(self, messages: list[dict], **extra) -> dict:
        payload = {"model": self.settings.generation_model, "messages": messages, **extra}
        if self.settings.openrouter_fallback_models:
            # OpenRouter tries these in order if the main model is rate limited or down.
            payload["models"] = [self.settings.generation_model, *self.settings.openrouter_fallback_models]
        return payload

    def _check(self, response) -> None:
        if response.status_code < 400:
            return
        try:
            message = _openrouter_error_message(response.json())
        except ValueError:
            message = response.text
        if response.status_code == 401:
            raise ConfigurationError(f"OpenRouter rejected the API key ({message}). Check OPENROUTER_API_KEY.")
        if response.status_code == 402:
            raise ConfigurationError(
                f"OpenRouter says this request needs credits ({message}). "
                "Use a free model: one ending in :free, or openrouter/free."
            )
        raise _OpenRouterHTTPError(response.status_code, f"OpenRouter error {response.status_code}: {message}")

    def _unreachable(self) -> AppError:
        return AppError(f"Cannot reach OpenRouter at {self.settings.openrouter_base_url}. Check your connection.")

    def _timed_out(self) -> AppError:
        return AppError(
            f"OpenRouter took longer than {self.settings.openrouter_timeout}s to answer. "
            "Try another model or raise OPENROUTER_TIMEOUT."
        )

    def _post(self, payload: dict) -> dict:
        import httpx

        try:
            response = self.client.post("/chat/completions", json=payload)
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        except httpx.ReadTimeout as exc:
            raise self._timed_out() from exc
        if response.status_code == 404 and "tool" in response.text.lower():
            raise ToolsUnsupported(self.settings.generation_model)
        self._check(response)
        data = response.json()
        if data.get("error"):
            code = data["error"].get("code") if isinstance(data["error"], dict) else None
            raise _OpenRouterHTTPError(
                code if isinstance(code, int) else 502, f"OpenRouter error: {_openrouter_error_message(data)}"
            )
        return data

    # -- generation --------------------------------------------------------
    def stream(self, system: str, history: list[ChatTurn], prompt: str) -> Iterator[str]:
        import httpx

        messages = [{"role": "system", "content": system}]
        messages += [{"role": t.role, "content": t.content} for t in history]
        messages.append({"role": "user", "content": prompt})
        payload = self._payload(messages, stream=True, temperature=0.2)

        def open_stream():
            request = self.client.build_request("POST", "/chat/completions", json=payload)
            response = self.client.send(request, stream=True)
            if response.status_code >= 400:
                response.read()
                response.close()
                self._check(response)
            return response

        try:
            # Retry only while opening the stream: free models are often rate limited (429).
            response = with_retries(open_stream)
            try:
                for line in response.iter_lines():
                    # Server-sent events: "data: {...}"; lines starting with ":" are keep-alives.
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except ValueError:
                        continue
                    if event.get("error"):
                        raise AppError(f"OpenRouter error: {_openrouter_error_message(event)}")
                    for choice in event.get("choices") or []:
                        content = (choice.get("delta") or {}).get("content")
                        if content:
                            yield content
            finally:
                response.close()
        except httpx.ConnectError as exc:
            raise self._unreachable() from exc
        except httpx.ReadTimeout as exc:
            raise self._timed_out() from exc

    def chat_tools(self, system: str, messages: list[AgentMessage], tools: list[ToolSpec]) -> AgentReply:
        payload = self._payload(
            _openai_tool_messages(system, messages),
            tools=[
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
                }
                for t in tools
            ],
            temperature=0.1,
        )
        data = with_retries(lambda: self._post(payload))
        choices = data.get("choices") or []
        message = (choices[0].get("message") if choices else None) or {}
        calls = []
        for i, call in enumerate(message.get("tool_calls") or []):
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    args = {}
            calls.append(ToolCall(id=call.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))
        return AgentReply(text=message.get("content") or "", tool_calls=calls)


def _openai_tool_messages(system: str, messages: list[AgentMessage]) -> list[dict]:
    """Agent history in the OpenAI chat format that OpenRouter accepts."""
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
            out.append({"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content})
        else:
            out.append({"role": "user", "content": m.content})
    return out


def build_provider(settings: Settings) -> GeminiProvider | OllamaProvider | OpenRouterProvider:
    if settings.provider == "gemini":
        return GeminiProvider(settings)
    if settings.provider == "openrouter":
        return OpenRouterProvider(settings)
    return OllamaProvider(settings)
