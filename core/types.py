"""Tipe data bersama."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    chunk_id: str
    text: str
    doc_id: str
    filename: str
    scholarship_name: str
    category: str
    year: int  # 0 = tidak diketahui
    page: int
    chunk_index: int

    def metadata(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "scholarship_name": self.scholarship_name,
            "category": self.category,
            "year": self.year,
            "page": self.page,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_store(cls, chunk_id: str, text: str, meta: dict) -> "Chunk":
        return cls(
            chunk_id=chunk_id,
            text=text,
            doc_id=str(meta.get("doc_id", "")),
            filename=str(meta.get("filename", "")),
            scholarship_name=str(meta.get("scholarship_name", "")),
            category=str(meta.get("category", "")),
            year=int(meta.get("year", 0) or 0),
            page=int(meta.get("page", 0) or 0),
            chunk_index=int(meta.get("chunk_index", 0) or 0),
        )


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    rank: int
    method: str  # semantic | keyword | hybrid

    def to_dict(self) -> dict:
        c = self.chunk
        return {
            "chunk_id": c.chunk_id,
            "filename": c.filename,
            "scholarship_name": c.scholarship_name,
            "category": c.category,
            "year": c.year,
            "page": c.page,
            "text": c.text,
            "score": round(float(self.score), 4),
            "rank": self.rank,
            "method": self.method,
        }


@dataclass
class StudentProfile:
    nama: str = ""
    jenjang: str = ""            # D3 / D4 / S1 / S2 / S3
    status_pendidikan: str = ""
    bidang_studi: str = ""
    ipk: float | None = None
    semester: int | None = None
    usia: int | None = None
    prestasi: str = ""
    kondisi_ekonomi: str = ""
    minat_studi: str = ""
    tujuan_pendidikan: str = ""
    catatan: str = ""

    def is_empty(self) -> bool:
        return not any([self.jenjang, self.status_pendidikan, self.bidang_studi.strip(), self.ipk,
                        self.semester, self.usia, self.prestasi.strip(), self.kondisi_ekonomi,
                        self.minat_studi.strip(), self.tujuan_pendidikan.strip()])


JENJANG_OPTIONS = ["", "D3", "D4", "S1", "S2", "S3"]
STATUS_OPTIONS = ["", "Calon mahasiswa", "Mahasiswa aktif", "Lulusan / alumni"]
ECONOMIC_KURANG_MAMPU = "Kurang mampu / terdaftar DTKS-DTSEN"
ECONOMIC_OPTIONS = ["", ECONOMIC_KURANG_MAMPU, "Menengah", "Mampu", "Tidak ingin menjawab"]

# Status kriteria
SESUAI = "Sesuai"
TIDAK_SESUAI = "Tidak sesuai"
BELUM_DIKETAHUI = "Belum diketahui"


@dataclass
class Evidence:
    filename: str
    page: int
    snippet: str


@dataclass
class CriterionResult:
    key: str
    name: str
    requirement: str
    status: str
    reason: str
    evidence: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "key": self.key, "name": self.name, "requirement": self.requirement,
            "status": self.status, "reason": self.reason,
            "evidence": [e.__dict__ for e in self.evidence],
        }
