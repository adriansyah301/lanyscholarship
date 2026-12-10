"""AI Scholarship Agent: retrieval -> kandidat program -> rule-based matching -> narasi LLM."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable
from typing import Callable

from agent.eligibility import analyze, build_checklist
from core.config import Settings
from core.types import BELUM_DIKETAHUI, SESUAI, TIDAK_SESUAI, Chunk, CriterionResult, StudentProfile
from rag.llm import LLM, LLMUnavailable, llm_complete, llm_complete
from rag.prompts import agent_messages
from rag.retriever import Retriever
from services.profile import profile_to_text

logger = logging.getLogger(__name__)

CRITERIA_QUERIES = [
    "persyaratan umum pendaftar jenjang status pendidikan",
    "kriteria penerima IPK minimal prestasi akademik",
    "kondisi ekonomi kurang mampu DTKS penghasilan",
    "dokumen yang harus disiapkan pendaftaran",
    "batas usia semester program studi bidang",
]


@dataclass
class ProgramAnalysis:
    name: str
    retrieval_score: float
    criteria: list[CriterionResult]
    undetected: list[str]
    checklist: list[dict]
    sources: list[dict]
    categories: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)

    @property
    def counts(self) -> dict:
        c = {SESUAI: 0, TIDAK_SESUAI: 0, BELUM_DIKETAHUI: 0}
        for cr in self.criteria:
            c[cr.status] += 1
        return c

    @property
    def label(self) -> str:
        c = self.counts
        if not self.criteria:
            return "Kriteria belum terdeteksi — periksa dokumen resmi"
        if c[TIDAK_SESUAI]:
            return "Ada kriteria yang tidak sesuai"
        if c[BELUM_DIKETAHUI]:
            return "Belum dapat dipastikan — ada data yang perlu dilengkapi"
        return "Seluruh kriteria yang terdeteksi sesuai"

    def to_dict(self) -> dict:
        return {"name": self.name, "label": self.label, "counts": self.counts,
                "criteria": [c.to_dict() for c in self.criteria], "undetected": self.undetected,
                "checklist": self.checklist, "sources": self.sources,
                "categories": self.categories, "years": self.years}


@dataclass
class AgentResult:
    goal: str
    programs: list[ProgramAnalysis] = field(default_factory=list)
    narrative: str = ""
    used_llm: bool = False
    notice: str = ""
    error_code: str = ""

    def to_dict(self) -> dict:
        return {"goal": self.goal, "programs": [p.to_dict() for p in self.programs],
                "narrative": self.narrative, "used_llm": self.used_llm, "notice": self.notice}


class ScholarshipAgent:
    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings

    # 1-3: retrieval & kandidat
    def _candidates(self, profile: StudentProfile, goal: str, max_programs: int) -> list[tuple[str, float]]:
        query = " ".join(x for x in [goal, profile.minat_studi, profile.bidang_studi, profile.tujuan_pendidikan,
                                     profile.jenjang, "beasiswa persyaratan"] if x).strip()
        hits = self.retriever.search(query, "hybrid", k=self.settings.candidate_pool)
        scores: dict[str, float] = {}
        for h in hits:
            name = h.chunk.scholarship_name or h.chunk.filename
            scores[name] = scores.get(name, 0.0) + h.score
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:max_programs]

    # 4: kumpulkan bukti per program
    def _evidence_chunks(self, name: str) -> list[Chunk]:
        by_id: dict[str, Chunk] = {}
        for q in CRITERIA_QUERIES:
            for r in self.retriever.search(q, "hybrid", k=4, filters={"scholarship_name": name}):
                by_id.setdefault(r.chunk.chunk_id, r.chunk)
        return list(by_id.values())

    def run(self, profile: StudentProfile, goal: str, max_programs: int = 3,
            progress: Callable[[str, float], None] | None = None) -> AgentResult:
        """progress(pesan, fraksi 0..1) dipanggil pada tahap nyata (bukan animasi palsu)."""
        step = progress or (lambda msg, frac: None)
        goal = goal.strip() or "Cari beasiswa yang relevan dengan profil saya"
        if self.retriever.store.count() == 0:
            return AgentResult(goal, notice="Knowledge Base kosong. Unggah dan index dokumen beasiswa terlebih dahulu.")
        step("Mencari kandidat beasiswa di Knowledge Base…", 0.05)
        step("Mencari kandidat program di Knowledge Base…", 0.1)
        candidates = self._candidates(profile, goal, max_programs)
        if not candidates:
            return AgentResult(goal, notice="Tidak ada program beasiswa yang cocok ditemukan pada dokumen.")

        programs: list[ProgramAnalysis] = []
        for i, (name, score) in enumerate(candidates):
            step(f"Menganalisis persyaratan: {name}", 0.15 + 0.6 * i / len(candidates))
            chunks = self._evidence_chunks(name)
            criteria, undetected = analyze(profile, chunks)
            sources = sorted({(c.filename, c.page) for c in chunks})
            programs.append(ProgramAnalysis(
                name=name, retrieval_score=score, criteria=criteria, undetected=undetected,
                checklist=build_checklist(criteria, chunks),
                sources=[{"filename": f, "page": p} for f, p in sources],
                categories=sorted({c.category for c in chunks if c.category}),
                years=sorted({c.year for c in chunks if c.year}),
            ))
        programs.sort(key=lambda p: (p.counts[TIDAK_SESUAI], -p.counts[SESUAI], p.counts[BELUM_DIKETAHUI],
                                     -p.retrieval_score))
        result = AgentResult(goal, programs)
        step("Menyusun penjelasan…", 0.85)
        self._narrate(result, profile)
        step("Selesai", 1.0)
        return result

    # 8-9: narasi
    def _narrate(self, result: AgentResult, profile: StudentProfile) -> None:
        analysis_text = self._analysis_text(result)
        try:
            resp = llm_complete(self.llm, agent_messages(profile_to_text(profile), result.goal, analysis_text),
                                max_tokens=int(self.settings.max_output_tokens * 1.5))
            result.narrative, result.used_llm = resp.text, True
            if resp.truncated:
                result.notice = "Penjelasan LLM terpotong karena batas token; naikkan 'Max output tokens' di Pengaturan."
        except LLMUnavailable as exc:
            logger.info("LLM tidak tersedia untuk agent [%s]: %s", exc.code, exc)
            result.narrative = self._template_narrative(result)
            result.error_code = exc.code
            result.notice = (f"Mode tanpa LLM [{exc.label}]: {exc} {exc.hint} "
                             "Hasil rule-based di bawah tetap valid.").strip()

    @staticmethod
    def _analysis_text(result: AgentResult) -> str:
        lines = ["HASIL ANALISIS (rule-based):"]
        for i, p in enumerate(result.programs, start=1):
            lines.append(f"\n### Program {i}: {p.name} — {p.label}")
            for c in p.criteria:
                ev = "; ".join(f"({e.filename}, hlm. {e.page}) \"{e.snippet[:160]}\"" for e in c.evidence)
                lines.append(f"- {c.name}: {c.status}. Dokumen: {c.requirement}. Alasan: {c.reason}. Bukti: {ev}")
            if p.undetected:
                lines.append(f"- Tidak terdeteksi pada cuplikan: {', '.join(p.undetected)}")
            lines.append("Checklist: " + " | ".join(i["text"] for i in p.checklist))
        return "\n".join(lines)

    @staticmethod
    def _template_narrative(result: AgentResult) -> str:
        out = ["## Ringkasan", f"Ditemukan {len(result.programs)} program pada dokumen yang relevan dengan tujuan Anda. "
               "Status tiap kriteria dihitung berdasarkan aturan dan bukti dokumen; tidak ada perkiraan peluang diterima.", ""]
        out.append("## Rekomendasi per program")
        for p in result.programs:
            c = p.counts
            out.append(f"- **{p.name}** — {p.label} ({c[SESUAI]} sesuai, {c[TIDAK_SESUAI]} tidak sesuai, "
                       f"{c[BELUM_DIKETAHUI]} belum diketahui).")
        return "\n".join(out)
