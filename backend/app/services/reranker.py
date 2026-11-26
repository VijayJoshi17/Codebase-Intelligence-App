"""Optional cross-encoder reranking of hybrid search results.

Hybrid search (embeddings + BM25, fused with RRF) scores the question and each chunk separately.
A cross-encoder reads the question and a chunk *together* and scores how well the chunk answers
it, which is more accurate but too slow to run on every chunk, so it only re-orders the fused
candidates (``RERANK_POOL``, 25 by default).

The models are small ONNX exports run with ``onnxruntime`` and ``tokenizers`` (both already
installed with ChromaDB, so no PyTorch). They are downloaded from Hugging Face on first use and
cached. ``RERANKER=none`` (the default) turns reranking off; see the benchmark in
``backend/evaluation`` for how each option affects retrieval.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RerankerModel:
    repo: str
    onnx_file: str
    max_length: int = 512
    note: str = ""


MODELS: dict[str, RerankerModel] = {
    # ~90 MB, fast on CPU; trained on web search (MS MARCO).
    "minilm": RerankerModel("cross-encoder/ms-marco-MiniLM-L6-v2", "onnx/model.onnx", note="22M params"),
    # ~70 MB quantized; DeBERTa-v3, trained on broader data.
    "mxbai": RerankerModel("mixedbread-ai/mxbai-rerank-xsmall-v1", "onnx/model_quantized.onnx", note="70M params"),
    # ~280 MB int8; multilingual and trained with code search data.
    "jina": RerankerModel("jinaai/jina-reranker-v2-base-multilingual", "onnx/model_int8.onnx", 1024, "278M params"),
    # ~1.1 GB fp32; strong general reranker, slowest here.
    "bge": RerankerModel("BAAI/bge-reranker-base", "onnx/model.onnx", note="278M params"),
}


class CrossEncoder:
    def __init__(self, model: RerankerModel):
        self.model = model
        self._lock = threading.Lock()
        self._session = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        model_path = hf_hub_download(self.model.repo, self.model.onnx_file)
        tokenizer_path = hf_hub_download(self.model.repo, "tokenizer.json")
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_truncation(max_length=self.model.max_length)
        tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
        self._tokenizer = tokenizer

    def score(self, query: str, documents: list[str]) -> list[float]:
        """Relevance of each document to the query (higher is better; raw logits)."""
        if not documents:
            return []
        import numpy as np

        with self._lock:
            self._load()
            encodings = self._tokenizer.encode_batch([(query, doc) for doc in documents])
            feeds = {
                "input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64),
            }
            wanted = {i.name for i in self._session.get_inputs()}
            logits = self._session.run(None, {k: v for k, v in feeds.items() if k in wanted})[0]
        logits = np.asarray(logits, dtype=np.float32)
        if logits.ndim == 2:
            logits = logits[:, -1] if logits.shape[1] > 1 else logits[:, 0]
        return [float(x) for x in logits]


_lock = threading.Lock()
_loaded: dict[str, CrossEncoder] = {}


def get_reranker(name: str) -> CrossEncoder | None:
    """The cross-encoder called ``name`` (see MODELS), or None for "none" or an unknown name."""
    name = (name or "none").strip().lower()
    if name in {"", "none", "off", "false", "0"}:
        return None
    model = MODELS.get(name)
    if model is None:
        log.warning("Unknown RERANKER %r; choose one of: none, %s", name, ", ".join(MODELS))
        return None
    with _lock:
        if name not in _loaded:
            _loaded[name] = CrossEncoder(model)
        return _loaded[name]


def rerank_text(header: str, context: str | None, text: str, limit: int = 1800) -> str:
    """What the cross-encoder reads for a chunk: where it is, what it belongs to, then the code."""
    context_line = f"\nIn: {context}" if context else ""
    return f"{header}{context_line}\n{text}"[:limit]


def weight_bonus(weight: float) -> float:
    """Turns a path down-weighting factor (tests, docs, type files) into a logit offset."""
    return math.log(weight) if weight > 0 else -10.0
