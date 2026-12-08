from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "do",
    "does",
    "you",
    "your",
    "i",
    "my",
    "me",
    "we",
    "to",
    "of",
    "for",
    "and",
    "or",
    "in",
    "on",
    "at",
    "it",
    "can",
    "what",
    "how",
    "much",
    "be",
    "with",
    "this",
    "that",
    "there",
    "any",
    "have",
    "has",
    "will",
    "about",
}


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (n, dim) array of L2-normalised vectors."""
        ...


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str = "text-embedding-3-small", batch_size: int = 64):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.batch_size = batch_size
        self.name = f"openai:{model}"

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(
                model=self.model, input=texts[i : i + self.batch_size]
            )
            vectors.extend(item.embedding for item in resp.data)
        return _normalise(np.asarray(vectors, dtype=np.float32))


class HashEmbedder:
    """Offline lexical embedder: hashed bag of word unigrams + light stemming.

    Not semantic, but deterministic, free and good enough for a keyword-heavy FAQ.
    Used in tests, CI and when no OpenAI key is configured.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hash:{dim}"

    @staticmethod
    def _tokens(text: str) -> list[str]:
        out = []
        for tok in _TOKEN.findall(text.lower()):
            if tok in _STOPWORDS or len(tok) < 2:
                continue
            if tok.isascii() and len(tok) > 4:
                tok = re.sub(r"(ing|es|s|ed)$", "", tok)
            out.append(tok)
        return out

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in self._tokens(text):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                matrix[row, h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return _normalise(matrix)
