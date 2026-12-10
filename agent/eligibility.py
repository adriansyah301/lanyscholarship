"""Rule-Based Eligibility Matching.

Persyaratan diekstrak dari teks dokumen hasil retrieval memakai pola (regex), lalu dibandingkan
dengan profil mahasiswa. Setiap kriteria diklasifikasikan menjadi Sesuai / Tidak sesuai / Belum diketahui.
Tidak ada skor probabilitas kelulusan. Ekstraksi bersifat otomatis dan HARUS diverifikasi pada dokumen resmi.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from core.types import (BELUM_DIKETAHUI, ECONOMIC_KURANG_MAMPU, SESUAI, TIDAK_SESUAI, Chunk,
                        CriterionResult, Evidence, StudentProfile)

FLAGS = re.IGNORECASE


@dataclass
class Requirement:
    value: object
    text: str
    evidence: list[Evidence] = field(default_factory=list)


def _snippet(text: str, start: int, end: int, before: int = 90, after: int = 130) -> str:
    s = max(0, start - before)
    e = min(len(text), end + after)
    out = re.sub(r"\s+", " ", text[s:e]).strip()
    return ("…" if s > 0 else "") + out + ("…" if e < len(text) else "")


def _evidence(chunk: Chunk, m: re.Match) -> Evidence:
    return Evidence(chunk.filename, chunk.page, _snippet(chunk.text, m.start(), m.end()))


def _num(s: str) -> float:
    return float(s.replace(",", "."))


def _dedupe(evs: list[Evidence], limit: int = 2) -> list[Evidence]:
    seen, out = set(), []
    for e in evs:
        key = (e.filename, e.page)
        if key not in seen:
            seen.add(key)
            out.append(e)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- jenjang
LEVEL_PATTERNS = {
    "D3": r"\b(?:D-?3|diploma\s*(?:tiga|3|iii))\b",
    "D4": r"\b(?:D-?4|sarjana\s+terapan|diploma\s*(?:empat|4|iv))\b",
    "S1": r"\b(?:S-?1|strata\s*(?:1|satu)|sarjana(?!\s+terapan))\b",
    "S2": r"\b(?:S-?2|magister|master|strata\s*(?:2|dua))\b",
    "S3": r"\b(?:S-?3|doktor(?:al)?|doctoral|doctorate|strata\s*(?:3|tiga))\b",
}
_PREREQ = re.compile(r"(lulusan|lulus|ijazah|gelar|bergelar|alumni|memiliki)\s*$", FLAGS)


def extract_jenjang(chunks: list[Chunk]) -> Requirement | None:
    found: dict[str, list[Evidence]] = {}
    for c in chunks:
        for level, pat in LEVEL_PATTERNS.items():
            for m in re.finditer(pat, c.text, FLAGS):
                if _PREREQ.search(c.text[max(0, m.start() - 30):m.start()]):
                    continue  # prasyarat (mis. "lulusan S1"), bukan jenjang tujuan
                found.setdefault(level, []).append(_evidence(c, m))
    if not found:
        return None
    levels = sorted(found)
    evs = _dedupe([e for lv in levels for e in found[lv]])
    return Requirement(levels, "Jenjang yang disebut dokumen: " + ", ".join(levels), evs)


def match_jenjang(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if not p.jenjang:
        return BELUM_DIKETAHUI, "Jenjang pendidikan belum diisi di profil."
    if p.jenjang in r.value:
        return SESUAI, f"Jenjang profil ({p.jenjang}) termasuk jenjang yang disebut dokumen."
    return TIDAK_SESUAI, f"Jenjang profil ({p.jenjang}) tidak termasuk jenjang yang disebut dokumen ({', '.join(r.value)})."


# ---------------------------------------------------------------- status pendidikan
STATUS_PATTERNS = {
    "Calon mahasiswa": r"calon\s+mahasiswa|mahasiswa\s+baru|lulusan\s+(?:SMA|SMK|MA)\b|siswa\s+kelas\s+(?:12|XII)",
    "Mahasiswa aktif": r"mahasiswa\s+aktif|terdaftar\s+(?:sebagai\s+)?mahasiswa|mahasiswa\s+semester",
    "Lulusan / alumni": r"\balumni\b|fresh\s+graduate|lulusan\s+perguruan\s+tinggi",
}


def extract_status(chunks: list[Chunk]) -> Requirement | None:
    found: dict[str, list[Evidence]] = {}
    for c in chunks:
        for status, pat in STATUS_PATTERNS.items():
            for m in re.finditer(pat, c.text, FLAGS):
                found.setdefault(status, []).append(_evidence(c, m))
    if not found:
        return None
    keys = sorted(found)
    return Requirement(keys, "Status pendidikan yang disebut dokumen: " + ", ".join(keys),
                       _dedupe([e for k in keys for e in found[k]]))


def match_status(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if not p.status_pendidikan:
        return BELUM_DIKETAHUI, "Status pendidikan belum diisi di profil."
    if p.status_pendidikan in r.value:
        return SESUAI, f"Status profil ({p.status_pendidikan}) disebut dokumen."
    return TIDAK_SESUAI, f"Status profil ({p.status_pendidikan}) tidak disebut dokumen (dokumen menyebut: {', '.join(r.value)})."


# ---------------------------------------------------------------- IPK
_IPK_A = re.compile(
    r"(?:IPK|indeks\s+prestasi\s+kumulatif)[^\d\n]{0,40}?(?:minimal|minimum|min\.?|paling\s+rendah|"
    r"sekurang-kurangnya|tidak\s+kurang\s+dari|≥|>=)[^\d\n]{0,10}(\d(?:[.,]\d{1,2})?)", FLAGS)
_IPK_B = re.compile(
    r"(?:minimal|minimum|paling\s+rendah|sekurang-kurangnya)[^\d\n]{0,20}(?:IPK|indeks\s+prestasi\s+kumulatif)"
    r"[^\d\n]{0,15}(\d(?:[.,]\d{1,2})?)", FLAGS)


def extract_ipk(chunks: list[Chunk]) -> Requirement | None:
    values: dict[float, list[Evidence]] = {}
    for c in chunks:
        for pat in (_IPK_A, _IPK_B):
            for m in pat.finditer(c.text):
                v = _num(m.group(1))
                if 1.0 <= v <= 4.0:
                    values.setdefault(v, []).append(_evidence(c, m))
    if not values:
        return None
    vals = sorted(values)
    label = ", ".join(f"{v:.2f}" for v in vals)
    return Requirement(vals, f"IPK minimal yang disebut dokumen: {label}", _dedupe([e for v in vals for e in values[v]]))


def match_ipk(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if p.ipk is None:
        return BELUM_DIKETAHUI, "IPK belum diisi di profil."
    lo, hi = min(r.value), max(r.value)
    if p.ipk >= hi:
        return SESUAI, f"IPK profil ({p.ipk:.2f}) memenuhi batas minimal {hi:.2f}."
    if p.ipk < lo:
        return TIDAK_SESUAI, f"IPK profil ({p.ipk:.2f}) di bawah batas minimal {lo:.2f}."
    return BELUM_DIKETAHUI, (f"Dokumen menyebut beberapa batas IPK ({lo:.2f}–{hi:.2f}); "
                             "cek batas yang berlaku untuk jalur/program Anda.")


# ---------------------------------------------------------------- semester
_SEM_RANGE = re.compile(
    r"semester\s*(\d{1,2})\s*(?:-|–|sampai(?:\s+dengan)?|s\.?d\.?|hingga)\s*(?:semester\s*)?(\d{1,2})", FLAGS)
_SEM_MIN = re.compile(r"(?:minimal|paling\s+rendah|minimum)\s+semester\s*(\d{1,2})", FLAGS)
_SEM_MAX = re.compile(r"(?:maksimal|maksimum|paling\s+tinggi)\s+semester\s*(\d{1,2})", FLAGS)


def extract_semester(chunks: list[Chunk]) -> Requirement | None:
    lo = hi = None
    evs: list[Evidence] = []
    for c in chunks:
        for m in _SEM_RANGE.finditer(c.text):
            a, b = int(m.group(1)), int(m.group(2))
            if 1 <= a <= b <= 14:
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
                evs.append(_evidence(c, m))
        for m in _SEM_MIN.finditer(c.text):
            lo = int(m.group(1)) if lo is None else min(lo, int(m.group(1)))
            evs.append(_evidence(c, m))
        for m in _SEM_MAX.finditer(c.text):
            hi = int(m.group(1)) if hi is None else max(hi, int(m.group(1)))
            evs.append(_evidence(c, m))
    if lo is None and hi is None:
        return None
    text = f"Semester yang disebut dokumen: {lo if lo else '…'} s.d. {hi if hi else '…'}"
    return Requirement((lo, hi), text, _dedupe(evs))


def match_semester(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if p.semester is None:
        return BELUM_DIKETAHUI, "Semester belum diisi di profil."
    lo, hi = r.value
    if (lo and p.semester < lo) or (hi and p.semester > hi):
        return TIDAK_SESUAI, f"Semester profil ({p.semester}) di luar rentang yang disebut dokumen."
    return SESUAI, f"Semester profil ({p.semester}) berada dalam rentang yang disebut dokumen."


# ---------------------------------------------------------------- usia
_USIA = re.compile(
    r"(?:usia|umur|berusia)[^.\n]{0,60}?(?:maksimal|maksimum|paling\s+tinggi|tidak\s+lebih\s+dari|tidak\s+melebihi)"
    r"\s*(\d{2})\s*(?:\([^)]*\)\s*)?tahun", FLAGS)


def extract_usia(chunks: list[Chunk]) -> Requirement | None:
    vals: dict[int, list[Evidence]] = {}
    for c in chunks:
        for m in _USIA.finditer(c.text):
            v = int(m.group(1))
            if 15 <= v <= 60:
                vals.setdefault(v, []).append(_evidence(c, m))
    if not vals:
        return None
    ordered = sorted(vals)
    return Requirement(ordered, "Usia maksimal yang disebut dokumen: " + ", ".join(f"{v} tahun" for v in ordered),
                       _dedupe([e for v in ordered for e in vals[v]]))


def match_usia(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if p.usia is None:
        return BELUM_DIKETAHUI, "Usia belum diisi di profil."
    lo, hi = min(r.value), max(r.value)
    if p.usia <= lo:
        return SESUAI, f"Usia profil ({p.usia}) tidak melebihi batas {lo} tahun."
    if p.usia > hi:
        return TIDAK_SESUAI, f"Usia profil ({p.usia}) melebihi batas maksimal {hi} tahun."
    return BELUM_DIKETAHUI, "Dokumen menyebut beberapa batas usia; cek batas yang berlaku untuk program Anda."


# ---------------------------------------------------------------- ekonomi
_EKO = re.compile(
    r"kurang\s+mampu|tidak\s+mampu|ekonomi\s+(?:rendah|lemah|terbatas)|\bDTKS\b|\bDTSEN\b|\bP3KE\b|"
    r"\bSKTM\b|pemegang\s+KIP|penerima\s+KIP", FLAGS)
_JALUR = re.compile(r"afirmasi|jalur\s+prestasi|berprestasi\s+atau|atau\s+berprestasi|jalur\s+(?:non|lain)", FLAGS)


def extract_ekonomi(chunks: list[Chunk]) -> Requirement | None:
    evs, multi = [], False
    for c in chunks:
        for m in _EKO.finditer(c.text):
            evs.append(_evidence(c, m))
        if _JALUR.search(c.text):
            multi = True
    if not evs:
        return None
    return Requirement({"multi_jalur": multi},
                       "Dokumen menyebut kriteria kondisi ekonomi (mis. kurang mampu / DTKS-DTSEN / KIP)", _dedupe(evs))


def match_ekonomi(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if p.kondisi_ekonomi in ("", "Tidak ingin menjawab"):
        return BELUM_DIKETAHUI, "Kondisi ekonomi belum diisi di profil (opsional)."
    if p.kondisi_ekonomi == ECONOMIC_KURANG_MAMPU:
        return SESUAI, "Profil menyatakan kondisi ekonomi kurang mampu / terdaftar DTKS-DTSEN; bukti resmi tetap diperlukan."
    if r.value.get("multi_jalur"):
        return BELUM_DIKETAHUI, "Dokumen memuat beberapa jalur/kategori; cek apakah ada jalur yang tidak mensyaratkan kondisi ekonomi."
    return TIDAK_SESUAI, "Dokumen menyebut kriteria ekonomi kurang mampu, sedangkan profil menyatakan kondisi ekonomi lebih mampu."


# ---------------------------------------------------------------- prestasi
_PRESTASI = re.compile(r"prestasi\s+(?:akademik|non-?akademik)|berprestasi|\bjuara\b|sertifikat\s+prestasi|penghargaan", FLAGS)


def extract_prestasi(chunks: list[Chunk]) -> Requirement | None:
    evs = [_evidence(c, m) for c in chunks for m in _PRESTASI.finditer(c.text)]
    if not evs:
        return None
    return Requirement(True, "Dokumen menyebut prestasi sebagai kriteria atau bahan pertimbangan", _dedupe(evs))


def match_prestasi(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if p.prestasi.strip():
        return SESUAI, "Profil mencantumkan prestasi; tingkat/jenis prestasi dan bukti perlu dicocokkan manual dengan dokumen."
    return BELUM_DIKETAHUI, "Prestasi belum diisi di profil."


# ---------------------------------------------------------------- bidang studi
FIELD_TERMS = ["teknik", "teknologi", "saintek", "sains", "stem", "kesehatan", "kedokteran", "keperawatan", "pendidikan",
               "keguruan", "ekonomi", "bisnis", "manajemen", "hukum", "sosial", "humaniora", "pertanian", "kelautan",
               "seni", "bahasa", "agama", "informatika", "komputer", "matematika", "energi", "lingkungan"]
_FIELD_CTX = re.compile(r"(?:bidang|rumpun|program\s+studi|prodi)[^.\n]{0,100}", FLAGS)


def extract_bidang(chunks: list[Chunk]) -> Requirement | None:
    terms: set[str] = set()
    evs: list[Evidence] = []
    for c in chunks:
        for m in _FIELD_CTX.finditer(c.text):
            hit = {t for t in FIELD_TERMS if re.search(rf"\b{t}", m.group(0), FLAGS)}
            if hit:
                terms |= hit
                evs.append(_evidence(c, m))
    if not terms:
        return None
    return Requirement(sorted(terms), "Bidang/rumpun yang disebut dokumen: " + ", ".join(sorted(terms)), _dedupe(evs))


def match_bidang(p: StudentProfile, r: Requirement) -> tuple[str, str]:
    if not p.bidang_studi.strip():
        return BELUM_DIKETAHUI, "Bidang studi belum diisi di profil."
    prof = p.bidang_studi.lower()
    if any(t in prof or prof in t for t in r.value):
        return SESUAI, "Bidang studi profil sejalan dengan bidang yang disebut dokumen."
    return BELUM_DIKETAHUI, "Tidak ada kecocokan langsung dengan bidang yang disebut; cek daftar program studi pada dokumen resmi."


RULES: list[tuple[str, str, Callable, Callable]] = [
    ("jenjang", "Jenjang pendidikan", extract_jenjang, match_jenjang),
    ("status", "Status pendidikan", extract_status, match_status),
    ("ipk", "IPK minimal", extract_ipk, match_ipk),
    ("semester", "Semester", extract_semester, match_semester),
    ("usia", "Usia maksimal", extract_usia, match_usia),
    ("ekonomi", "Kondisi ekonomi", extract_ekonomi, match_ekonomi),
    ("prestasi", "Prestasi", extract_prestasi, match_prestasi),
    ("bidang", "Bidang studi", extract_bidang, match_bidang),
]


def analyze(profile: StudentProfile, chunks: list[Chunk]) -> tuple[list[CriterionResult], list[str]]:
    """Kembalikan (kriteria yang terdeteksi, nama kriteria yang tidak terdeteksi di cuplikan)."""
    results: list[CriterionResult] = []
    undetected: list[str] = []
    for key, name, extract, match in RULES:
        req = extract(chunks)
        if req is None:
            undetected.append(name)
            continue
        status, reason = match(profile, req)
        results.append(CriterionResult(key, name, req.text, status, reason, req.evidence))
    return results, undetected


# ---------------------------------------------------------------- checklist dokumen
DOC_ITEMS = {
    "KTP / identitas": r"\bKTP\b|kartu\s+tanda\s+penduduk",
    "Kartu Keluarga": r"kartu\s+keluarga|\bKK\b",
    "Transkrip nilai": r"transkrip",
    "Ijazah / surat keterangan lulus": r"ijazah|surat\s+keterangan\s+lulus|\bSKL\b",
    "Rapor": r"\brapor\b",
    "Bukti kondisi ekonomi (SKTM/DTKS/slip gaji)": r"\bSKTM\b|tidak\s+mampu|\bDTKS\b|\bDTSEN\b|slip\s+gaji|penghasilan\s+orang\s*tua",
    "Sertifikat/piagam prestasi": r"sertifikat|piagam",
    "Surat rekomendasi": r"surat\s+rekomendasi",
    "Esai / surat motivasi": r"\besai\b|\bessay\b|surat\s+motivasi|motivation\s+letter",
    "CV / daftar riwayat hidup": r"\bCV\b|curriculum\s+vitae|riwayat\s+hidup",
    "Pas foto": r"pas\s*foto",
    "Surat keterangan aktif kuliah": r"surat\s+keterangan\s+(?:mahasiswa\s+)?aktif",
    "Proposal / rencana studi": r"proposal|rencana\s+studi|study\s+plan",
    "Sertifikat bahasa (TOEFL/IELTS)": r"TOEFL|IELTS|TOEIC|sertifikat\s+bahasa",
    "Surat pernyataan": r"surat\s+pernyataan",
}


def build_checklist(criteria: list[CriterionResult], chunks: list[Chunk]) -> list[dict]:
    items: list[dict] = []
    for label, pat in DOC_ITEMS.items():
        for c in chunks:
            m = re.search(pat, c.text, FLAGS)
            if m:
                items.append({"text": f"Siapkan: {label}", "type": "dokumen", "source": f"{c.filename}, hlm. {c.page}"})
                break
    for cr in criteria:
        if cr.status == BELUM_DIKETAHUI:
            items.append({"text": f"Lengkapi/cek: {cr.name} — {cr.reason}", "type": "periksa", "source": ""})
        elif cr.status == TIDAK_SESUAI:
            items.append({"text": f"Tinjau ulang: {cr.name} — {cr.reason}", "type": "peringatan", "source": ""})
    items.append({"text": "Verifikasi seluruh persyaratan, jadwal, dan nominal pada dokumen/pengumuman resmi penyelenggara.",
                  "type": "periksa", "source": ""})
    return items
