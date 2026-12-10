"""Retriever: semantic, keyword (BM25), dan hybrid dengan Reciprocal Rank Fusion."""
from __future__ import annotations

from core.config import Settings
from core.types import Chunk, Retrieved
from rag.embedder import Embedder
from rag.keyword import BM25Index
from rag.vector_store import VectorStore

METHODS = ("semantic", "keyword", "hybrid")


def rrf_fuse(rankings: list[list[Chunk]], k: int = 60) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion: skor(d) = sum 1/(k + rank_i(d))."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            by_id[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(by_id[cid], s) for cid, s in ordered]


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.settings = settings
        self._bm25: BM25Index | None = None
        self._bm25_count = -1

    def invalidate(self) -> None:
        self._bm25 = None
        self._bm25_count = -1

    def _keyword_index(self) -> BM25Index:
        n = self.store.count()
        if self._bm25 is None or self._bm25_count != n:
            self._bm25 = BM25Index(self.store.all_chunks())
            self._bm25_count = n
        return self._bm25

    @staticmethod
    def _where_chroma(filters: dict | None) -> dict | None:
        if not filters:
            return None
        items = [{k: v} for k, v in filters.items() if v not in (None, "")]
        if not items:
            return None
        return items[0] if len(items) == 1 else {"$and": items}

    def _semantic(self, query: str, n: int, filters: dict | None) -> list[tuple[Chunk, float]]:
        emb = self.embedder.encode([query])[0]
        return self.store.query(emb, n, self._where_chroma(filters))

    def _keyword(self, query: str, n: int, filters: dict | None) -> list[tuple[Chunk, float]]:
        where = {k: v for k, v in (filters or {}).items() if v not in (None, "")}
        return self._keyword_index().search(query, n, where or None)

    def search(self, query: str, method: str = "hybrid", k: int | None = None,
               filters: dict | None = None) -> list[Retrieved]:
        if method not in METHODS:
            raise ValueError(f"Metode tidak dikenal: {method}")
        k = k or self.settings.top_k
        if not query.strip() or self.store.count() == 0:
            return []
        pool = max(self.settings.candidate_pool, k)
        if method == "semantic":
            hits = self._semantic(query, k, filters)
        elif method == "keyword":
            hits = self._keyword(query, k, filters)
        else:
            sem = self._semantic(query, pool, filters)
            kw = self._keyword(query, pool, filters)
            hits = rrf_fuse([[c for c, _ in sem], [c for c, _ in kw]], self.settings.rrf_k)[:k]
        return [Retrieved(chunk=c, score=s, rank=i, method=method) for i, (c, s) in enumerate(hits, start=1)]
