"""In-memory document store with hybrid (vector + BM25) retrieval.

Why in-memory? A user brings one resume and a handful of job posts: a few
hundred chunks at most. A brute-force cosine over a numpy matrix is sub-millisecond
at that size, has zero ops cost, and is trivially testable. The `VectorStore`
surface is small on purpose so it can be swapped for pgvector / OpenSearch later.

Why hybrid? Skill names ("Kubernetes", "GraphQL", "SOC 2") are exact tokens where
keyword search beats embeddings, while questions like "am I senior enough" need
semantics. Reciprocal Rank Fusion merges both without having to tune score scales.
"""

from __future__ import annotations

import math
import threading
import uuid
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .embeddings import Embedder, tokenize
from .ingest import Chunk


@dataclass
class Document:
    id: str
    title: str
    kind: str  # "resume" | "job"
    filename: str
    text: str
    label: str = ""  # e.g. "Job #2"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    label: str = ""


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.docs = docs
        self.tf = [Counter(d) for d in docs]
        self.avgdl = (sum(len(d) for d in docs) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        for i, (tf, d) in enumerate(zip(self.tf, self.docs, strict=True)):
            denom_norm = self.k1 * (1 - self.b + self.b * len(d) / (self.avgdl or 1))
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / (f + denom_norm)
            out[i] = s
        return out


@dataclass
class VectorStore:
    embedder: Embedder
    documents: dict[str, Document] = field(default_factory=dict)
    chunks: list[Chunk] = field(default_factory=list)
    _matrix: np.ndarray | None = None
    _bm25: _BM25 | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)

    # ---- writes -----------------------------------------------------------
    def add(self, doc: Document, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Document produced no text chunks")
        vectors = self.embedder.embed_documents([c.embedding_text for c in chunks])
        with self._lock:
            if doc.kind == "resume":  # one active resume at a time keeps the UX simple
                for old in [d for d in self.documents.values() if d.kind == "resume"]:
                    self._remove_unlocked(old.id)
            self.documents[doc.id] = doc
            self.chunks.extend(chunks)
            self._matrix = vectors if self._matrix is None or len(self._matrix) == 0 else np.vstack([self._matrix, vectors])
            self._relabel_unlocked()
            self._rebuild_bm25_unlocked()

    def remove(self, doc_id: str) -> bool:
        with self._lock:
            found = self._remove_unlocked(doc_id)
            self._relabel_unlocked()
            self._rebuild_bm25_unlocked()
            return found

    def clear(self) -> None:
        with self._lock:
            self.documents.clear()
            self.chunks.clear()
            self._matrix = None
            self._bm25 = None

    def _remove_unlocked(self, doc_id: str) -> bool:
        if doc_id not in self.documents:
            return False
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self._matrix = self._matrix[keep] if self._matrix is not None and keep else None
        del self.documents[doc_id]
        return True

    def _relabel_unlocked(self) -> None:
        n = 0
        for d in self.documents.values():  # dicts keep insertion order
            if d.kind == "job":
                n += 1
                d.label = f"Job #{n}"
            else:
                d.label = "Resume"

    def _rebuild_bm25_unlocked(self) -> None:
        self._bm25 = _BM25([tokenize(c.embedding_text) for c in self.chunks]) if self.chunks else None

    # ---- reads ------------------------------------------------------------
    @property
    def resume(self) -> Document | None:
        return next((d for d in self.documents.values() if d.kind == "resume"), None)

    @property
    def jobs(self) -> list[Document]:
        return [d for d in self.documents.values() if d.kind == "job"]

    def search(self, query: str, k: int, kind: str | None = None, doc_ids: set[str] | None = None, rrf_k: int = 60) -> list[ScoredChunk]:
        with self._lock:
            if not self.chunks or self._matrix is None or self._bm25 is None:
                return []
            mask = np.array([(kind is None or c.doc_kind == kind) and (doc_ids is None or c.doc_id in doc_ids) for c in self.chunks])
            if not mask.any():
                return []
            q_vec = self.embedder.embed_query(query)
            dense = self._matrix @ q_vec
            sparse = self._bm25.scores(tokenize(query))
            candidates = np.flatnonzero(mask)
            dense_rank = candidates[np.argsort(-dense[candidates])]
            sparse_rank = candidates[np.argsort(-sparse[candidates])]
            fused: dict[int, float] = {}
            for rank, idx in enumerate(dense_rank):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
            for rank, idx in enumerate(sparse_rank):
                if sparse[idx] <= 0:  # no keyword overlap: don't reward it for being "ranked"
                    break
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank + 1)
            best = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
            return [ScoredChunk(chunk=self.chunks[i], score=float(s), label=self.documents[self.chunks[i].doc_id].label) for i, s in best]


def new_doc_id() -> str:
    return uuid.uuid4().hex[:12]
