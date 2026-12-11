"""Embedding backends behind one tiny interface.

* FastEmbedEmbedder: BAAI/bge-small-en-v1.5 via ONNX runtime. Runs locally on CPU,
  ~130 MB download on first use, no API key and no torch dependency.
* HashingEmbedder: deterministic bag-of-words hashing. Zero downloads; used in
  tests and as a fallback when the model can't be fetched (e.g. offline CI).
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def tokenize(text: str) -> list[str]:
    return [t.strip(".") for t in _TOKEN_RE.findall(text.lower()) if t.strip(".")]


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _l2_normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class HashingEmbedder:
    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        tokens = tokenize(text)
        grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:], strict=False)]
        for g in grams:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _l2_normalize(self._vec(text)[None, :])[0]


class FastEmbedEmbedder:
    # bge models are trained with an instruction prefix on the query side only.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding  # imported lazily: heavy

        self._model = TextEmbedding(model_name=model_name)
        self.name = model_name

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return _l2_normalize(np.array(list(self._model.embed(texts)), dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.array(list(self._model.embed([self.QUERY_PREFIX + text]))[0], dtype=np.float32)
        return _l2_normalize(vec[None, :])[0]


def build_embedder(backend: str, model_name: str) -> Embedder:
    if backend == "fastembed":
        try:
            return FastEmbedEmbedder(model_name)
        except Exception as exc:  # noqa: BLE001 - any failure here should degrade, not crash startup
            log.warning("fastembed unavailable (%s); falling back to hashing embedder", exc)
    return HashingEmbedder()
