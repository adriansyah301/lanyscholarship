"""Metrik evaluasi retrieval: Hit Rate@K, Precision@K, Recall@K, MRR.

Definisi:
- Unit relevan = pasangan (dokumen, halaman) pada ground truth; jika halaman tidak ditentukan,
  unit = dokumen saja.
- Hit@K       = 1 jika ada >= 1 chunk relevan pada K teratas, selain itu 0.
- Precision@K = (jumlah chunk relevan pada K teratas) / K.
- Recall@K    = (jumlah unit relevan berbeda yang ditemukan pada K teratas) / (jumlah unit relevan).
- MRR         = 1 / (peringkat chunk relevan pertama) dalam K_max teratas, 0 jika tidak ada.
"""
from __future__ import annotations

from dataclasses import dataclass

Unit = tuple[str, int | None]  # (filename, page|None)


def matched_unit(filename: str, page: int, ground_truth: list[Unit]) -> Unit | None:
    for doc, pg in ground_truth:
        if doc == filename and (pg is None or pg == page):
            return (doc, pg)
    return None


@dataclass
class QueryMetrics:
    hit: float
    precision: float
    recall: float
    reciprocal_rank: float


def evaluate_ranking(retrieved: list[tuple[str, int]], ground_truth: list[Unit], k: int,
                     rank_depth: int | None = None) -> QueryMetrics:
    """retrieved: [(filename, page)] urut peringkat. rank_depth: kedalaman untuk MRR (default k)."""
    if not ground_truth:
        raise ValueError("ground_truth kosong")
    if k <= 0:
        raise ValueError("k harus > 0")
    topk = retrieved[:k]
    flags = [matched_unit(f, p, ground_truth) for f, p in topk]
    relevant_count = sum(u is not None for u in flags)
    found_units = {u for u in flags if u is not None}
    depth = rank_depth or k
    rr = 0.0
    for i, (f, p) in enumerate(retrieved[:depth], start=1):
        if matched_unit(f, p, ground_truth) is not None:
            rr = 1.0 / i
            break
    return QueryMetrics(
        hit=1.0 if relevant_count else 0.0,
        precision=relevant_count / k,
        recall=len(found_units) / len(set(ground_truth)),
        reciprocal_rank=rr,
    )


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
