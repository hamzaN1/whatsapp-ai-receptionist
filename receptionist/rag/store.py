"""Tiny in-process vector store.

A clinic FAQ is a few dozen chunks, so brute-force cosine similarity over a numpy
matrix is fast (microseconds) and needs no external service. Vectors are cached on
disk and only re-embedded when the knowledge files or the embedding model change.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunker import Chunk, load_knowledge
from .embedder import Embedder

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, vectors: np.ndarray):
        self.chunks = chunks
        self.embedder = embedder
        self.vectors = vectors

    @staticmethod
    def _fingerprint(chunks: list[Chunk], embedder: Embedder) -> str:
        h = hashlib.sha256(embedder.name.encode())
        for c in chunks:
            h.update(c.embed_text.encode())
        return h.hexdigest()

    @classmethod
    def build(
        cls, knowledge_dir: Path, embedder: Embedder, index_path: Path | None = None
    ) -> KnowledgeBase:
        chunks = load_knowledge(knowledge_dir)
        if not chunks:
            raise ValueError(f"No markdown files found in {knowledge_dir}")
        fingerprint = cls._fingerprint(chunks, embedder)

        if index_path and Path(index_path).exists():
            cached = np.load(index_path, allow_pickle=False)
            if str(cached["fingerprint"]) == fingerprint:
                log.info("Loaded %d cached knowledge vectors", len(chunks))
                return cls(chunks, embedder, cached["vectors"])

        log.info("Embedding %d knowledge chunks with %s", len(chunks), embedder.name)
        vectors = embedder.embed([c.embed_text for c in chunks])
        if index_path:
            Path(index_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez(index_path, vectors=vectors, fingerprint=np.array(fingerprint))
        return cls(chunks, embedder, vectors)

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        q = self.embedder.embed([query])[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [SearchHit(self.chunks[i], float(scores[i])) for i in top if scores[i] > 0]

    def search_json(self, query: str, k: int = 4) -> list[dict]:
        return [
            {
                "source": h.chunk.source,
                "section": h.chunk.heading,
                "text": h.chunk.text,
                "score": round(h.score, 3),
            }
            for h in self.search(query, k)
        ]

    def __repr__(self) -> str:  # pragma: no cover
        return json.dumps({"chunks": len(self.chunks), "embedder": self.embedder.name})
