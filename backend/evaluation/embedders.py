"""Extra embedders for benchmarking.

``minilm`` is Chroma's bundled all-MiniLM-L6-v2 ONNX model (about 80 MB, downloaded once to
``~/.cache/chroma``). It runs on CPU without Ollama or an API key, which makes it handy for
measuring retrieval quality on its own.
"""

from __future__ import annotations

from functools import cached_property


class MiniLMEmbedder:
    model_name = "all-MiniLM-L6-v2"

    @cached_property
    def _fn(self):
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

        return ONNXMiniLM_L6_V2()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]
