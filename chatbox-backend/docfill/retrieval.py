"""Hybrid (semantic + BM25) search over the blocks of one request.

Nothing is stored: the index lives only as long as the request.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import Counter

from .documents import Block, Document

logger = logging.getLogger(__name__)
VECTOR_WEIGHT, BM25_WEIGHT = 0.7, 0.3


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    terms = re.findall(r"[^\W_]+", re.sub(r"[\u3400-\u9fff]+", " ", text))
    for segment in re.findall(r"[\u3400-\u9fff]+", text):
        terms.extend(segment[i:i + 2] for i in range(max(len(segment) - 1, 1)))
    return terms


def bm25(query: str, texts: list[str]) -> list[float]:
    docs = [Counter(tokenize(text)) for text in texts]
    lengths = [sum(doc.values()) for doc in docs]
    average = sum(lengths) / max(len(docs), 1) or 1
    scores = [0.0] * len(docs)
    for term in set(tokenize(query)):
        frequency = sum(term in doc for doc in docs)
        idf = math.log(1 + (len(docs) - frequency + 0.5) / (frequency + 0.5))
        for i, doc in enumerate(docs):
            if doc[term]:
                scores[i] += idf * doc[term] * 2.5 / (doc[term] + 1.5 * (0.25 + 0.75 * lengths[i] / average))
    return scores


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class HybridIndex:
    """`embed` maps texts to vectors. Without it, search falls back to BM25 only."""

    def __init__(self, documents: list[Document], embed=None):
        self.items: list[tuple[Document, Block]] = [(d, b) for d in documents for b in d.blocks]
        self.embed = embed
        self.vectors: list[list[float]] | None = None
        if embed and self.items:
            try:
                self.vectors = embed([f"{d.name}: {b.text}" for d, b in self.items])
            except Exception:
                logger.warning("Embeddings unavailable; using keyword search only")

    def search(self, query: str, limit: int = 8) -> list[tuple[Document, Block, float]]:
        if not self.items:
            return []
        keyword = bm25(query, [block.text for _, block in self.items])
        top = max(keyword) or 1.0
        scores = [score / top for score in keyword]
        if self.vectors:
            try:
                target = self.embed([query])[0]
                scores = [VECTOR_WEIGHT * max(cosine(target, vector), 0) + BM25_WEIGHT * score
                          for vector, score in zip(self.vectors, scores)]
            except Exception:
                logger.warning("Query embedding failed; using keyword search only")
        ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:limit]
        return [(*self.items[i], round(scores[i], 3)) for i in ranked if scores[i] > 0]
