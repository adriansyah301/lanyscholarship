"""Menjalankan evaluasi retrieval pada dataset terverifikasi. Semua angka berasal dari eksekusi nyata."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable

from evaluation.dataset import EvalItem
from evaluation.metrics import evaluate_ranking, mean
from rag.retriever import METHODS, Retriever


def run_evaluation(retriever: Retriever, items: list[EvalItem], ks: tuple[int, ...] = (1, 3, 5),
                   methods: tuple[str, ...] = METHODS,
                   progress: Callable[[int, int], None] | None = None) -> dict:
    if not items:
        raise ValueError("Tidak ada item evaluasi terverifikasi.")
    kmax = max(ks)
    per_query: list[dict] = []
    total = len(items) * len(methods)
    done = 0
    for item in items:
        units = item.units()
        row = {"id": item.id, "question": item.question, "methods": {}}
        for method in methods:
            hits = retriever.search(item.question, method=method, k=kmax)
            ranking = [(h.chunk.filename, h.chunk.page) for h in hits]
            row["methods"][method] = {
                "retrieved": [{"rank": h.rank, "filename": h.chunk.filename, "page": h.chunk.page,
                               "score": round(h.score, 4)} for h in hits],
                "metrics": {str(k): _asdict(evaluate_ranking(ranking, units, k, rank_depth=kmax)) for k in ks},
            }
            done += 1
            if progress:
                progress(done, total)
        per_query.append(row)

    summary: dict = {}
    for method in methods:
        summary[method] = {}
        for k in ks:
            ms = [q["methods"][method]["metrics"][str(k)] for q in per_query]
            summary[method][str(k)] = {
                "hit_rate": mean([m["hit"] for m in ms]),
                "precision": mean([m["precision"] for m in ms]),
                "recall": mean([m["recall"] for m in ms]),
                "mrr": mean([m["reciprocal_rank"] for m in ms]),
            }
    return {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "n_questions": len(items),
        "ks": list(ks),
        "embedding_model": retriever.embedder.name,
        "settings": {"rrf_k": retriever.settings.rrf_k, "candidate_pool": retriever.settings.candidate_pool,
                     "chunk_size": retriever.settings.chunk_size, "chunk_overlap": retriever.settings.chunk_overlap},
        "indexed_chunks": retriever.store.count(),
        "summary": summary,
        "per_query": per_query,
    }


def _asdict(m) -> dict:
    return {"hit": m.hit, "precision": m.precision, "recall": m.recall, "reciprocal_rank": m.reciprocal_rank}


def save_result(result: dict, results_dir: Path) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def list_results(results_dir: Path) -> list[Path]:
    return sorted(results_dir.glob("eval_*.json"), reverse=True) if results_dir.exists() else []
