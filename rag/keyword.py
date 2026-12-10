"""Pencarian kata kunci BM25 (implementasi sendiri, tanpa dependensi tambahan)."""
from __future__ import annotations

import math
import re
from collections import Counter

from core.types import Chunk

STOPWORDS = set(
    "dan atau yang di ke dari untuk pada dengan adalah itu ini dalam oleh sebagai akan dapat dapatkah "
    "apa apakah bagaimana siapa kapan dimana mengapa saja para serta bagi juga sudah telah harus "
    "tidak bukan ada atau jika maka agar karena tersebut setiap yang nya lah kah the of and".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, n: int, where: dict | None = None) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        if not q or not self.chunks:
            return []
        scored = []
        for i, (chunk, tf) in enumerate(zip(self.chunks, self.docs)):
            if where and any(getattr(chunk, k, None) != v for k, v in where.items()):
                continue
            score = 0.0
            for t in q:
                f = tf.get(t, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1))
                score += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((chunk, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:n]
