"""An in-process stand-in for the Ollama HTTP API, for tests (and local UI demos)."""

from __future__ import annotations

import json

import httpx

from tests.conftest import FakeEmbedder


class FakeOllama:
    def __init__(self, models=("qwen2.5-coder:7b", "nomic-embed-text:latest"), reply="Hello from Ollama."):
        self.models = list(models)
        self.reply = reply
        self.tool_replies: list[dict] = []  # scripted non-streaming replies to /api/chat with tools
        self.no_tools = False  # simulate a model without tool support
        self.requests: list[dict] = []
        self.embedder = FakeEmbedder()
        self.down = False

    def _has(self, name: str) -> bool:
        return name in self.models or f"{name}:latest" in self.models

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("connection refused", request=request)
        body = json.loads(request.content) if request.content else {}
        self.requests.append({"path": request.url.path, "body": body})

        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m, "model": m} for m in self.models]})

        model = body.get("model", "")
        if not self._has(model):
            return httpx.Response(404, json={"error": f'model "{model}" not found, try pulling it first'})

        if request.url.path == "/api/embed":
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return httpx.Response(200, json={"model": model, "embeddings": [self.embedder._vector(t) for t in inputs]})

        if request.url.path == "/api/chat" and body.get("tools"):
            if self.no_tools:
                return httpx.Response(400, json={"error": f"registry.ollama.ai/library/{model} does not support tools"})
            message = self.tool_replies.pop(0) if self.tool_replies else {"role": "assistant", "content": "Done."}
            return httpx.Response(200, json={"model": model, "message": message, "done": True})

        if request.url.path == "/api/chat":
            words = self.reply.split(" ")
            lines = [
                json.dumps({"model": model, "message": {"role": "assistant", "content": w + " "}, "done": False})
                for w in words
            ]
            lines.append(json.dumps({"model": model, "message": {"role": "assistant", "content": ""}, "done": True}))
            return httpx.Response(200, content=("\n".join(lines) + "\n").encode())

        return httpx.Response(404, json={"error": "unknown endpoint"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)
