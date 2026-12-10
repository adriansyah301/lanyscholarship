"""Chunking teks per halaman dengan overlap pada batas kalimat/paragraf."""
from __future__ import annotations

import re

_SPLIT = re.compile(r"(?<=[.!?;:])\s+|\n+")


def _units(text: str) -> list[str]:
    parts = [p.strip() for p in _SPLIT.split(text) if p and p.strip()]
    return parts


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Pecah teks menjadi potongan <= chunk_size karakter (kecuali satu kalimat lebih panjang,
    yang dipotong keras). Overlap diambil dari kalimat-kalimat terakhir potongan sebelumnya."""
    if chunk_size <= 0:
        raise ValueError("chunk_size harus > 0")
    overlap = max(0, min(overlap, chunk_size // 2))
    units: list[str] = []
    for u in _units(text):
        while len(u) > chunk_size:
            units.append(u[:chunk_size])
            u = u[chunk_size:]
        if u:
            units.append(u)

    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for u in units:
        if current and size + len(u) + 1 > chunk_size:
            chunks.append(" ".join(current))
            tail: list[str] = []
            tail_len = 0
            for prev in reversed(current):
                if tail_len + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                tail_len += len(prev) + 1
            current, size = tail, tail_len
        current.append(u)
        size += len(u) + 1
    if current:
        last = " ".join(current)
        if not chunks or last != chunks[-1]:
            chunks.append(last)
    return [c for c in chunks if len(c.strip()) >= 20 or len(chunks) == 1]
