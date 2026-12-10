"""Penyimpanan profil mahasiswa (lokal, satu profil)."""
from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path

from core.types import StudentProfile


class ProfileService:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> StudentProfile:
        if not self.path.exists():
            return StudentProfile()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return StudentProfile()
        names = {f.name for f in fields(StudentProfile)}
        return StudentProfile(**{k: v for k, v in raw.items() if k in names})

    def save(self, profile: StudentProfile) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(profile), indent=2, ensure_ascii=False), encoding="utf-8")

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)


def profile_to_text(p: StudentProfile) -> str:
    rows = [
        ("Jenjang", p.jenjang), ("Status pendidikan", p.status_pendidikan), ("Bidang studi", p.bidang_studi),
        ("IPK", p.ipk), ("Semester", p.semester), ("Usia", p.usia), ("Prestasi", p.prestasi),
        ("Kondisi ekonomi", p.kondisi_ekonomi), ("Minat studi", p.minat_studi),
        ("Tujuan pendidikan", p.tujuan_pendidikan),
    ]
    return "\n".join(f"- {k}: {v}" for k, v in rows if v not in ("", None)) or "(profil belum diisi)"


def validate_profile(p: StudentProfile) -> tuple[list[str], list[str]]:
    """Kembalikan (error yang memblokir penyimpanan, peringatan)."""
    errors, warnings = [], []
    if p.ipk is not None and not (0.0 <= p.ipk <= 4.0):
        errors.append("IPK harus antara 0,00 dan 4,00 (skala 4).")
    if p.semester is not None and not (1 <= p.semester <= 14):
        errors.append("Semester harus antara 1 dan 14.")
    if p.usia is not None and not (15 <= p.usia <= 60):
        errors.append("Usia harus antara 15 dan 60 tahun.")
    if p.status_pendidikan == "Calon mahasiswa" and (p.semester or p.ipk):
        warnings.append("Status 'Calon mahasiswa' tetapi semester/IPK diisi. Pastikan status sudah benar.")
    if p.jenjang in ("D3", "D4", "S1") and p.semester and p.semester > 14:
        warnings.append("Semester terlalu tinggi untuk jenjang ini.")
    return errors, warnings


def completeness(p: StudentProfile) -> float:
    """Proporsi field matching yang terisi (0..1)."""
    vals = [p.jenjang, p.status_pendidikan, p.bidang_studi.strip(), p.ipk, p.semester, p.usia,
            p.prestasi.strip(), p.kondisi_ekonomi, p.minat_studi.strip(), p.tujuan_pendidikan.strip()]
    return sum(v not in ("", None) for v in vals) / len(vals)
