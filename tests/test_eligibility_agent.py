from agent.eligibility import analyze, build_checklist
from agent.scholarship_agent import ScholarshipAgent
from core.types import BELUM_DIKETAHUI, SESUAI, TIDAK_SESUAI, Chunk, StudentProfile
from tests.conftest import DownLLM, FakeLLM

TEXT = ("Pendaftar adalah calon mahasiswa jenjang S1 dari keluarga kurang mampu. IPK minimal 3,00. "
        "Usia maksimal 24 (dua puluh empat) tahun. Pendaftar lulusan S1 tidak diterima. "
        "Prestasi akademik menjadi pertimbangan. Wajib melampirkan KTP dan transkrip nilai.")


def chunks(text=TEXT):
    return [Chunk("c1", text, "d", "alfa.pdf", "Alfa", "Pedoman resmi", 2025, 3, 0)]


def by_key(results):
    return {r.key: r for r in results}


def test_all_match():
    p = StudentProfile(jenjang="S1", status_pendidikan="Calon mahasiswa", ipk=3.5, usia=19,
                       kondisi_ekonomi="Kurang mampu / terdaftar DTKS-DTSEN", prestasi="Juara olimpiade")
    res, undetected = analyze(p, chunks())
    r = by_key(res)
    assert r["jenjang"].status == SESUAI and r["ipk"].status == SESUAI
    assert r["usia"].status == SESUAI and r["ekonomi"].status == SESUAI and r["prestasi"].status == SESUAI
    assert "Semester" in undetected
    assert r["ipk"].evidence[0].page == 3 and "3,00" in r["ipk"].evidence[0].snippet


def test_mismatches():
    p = StudentProfile(jenjang="S2", ipk=2.9, usia=30, kondisi_ekonomi="Mampu")
    r = by_key(analyze(p, chunks())[0])
    assert r["jenjang"].status == TIDAK_SESUAI   # "lulusan S1" bukan jenjang tujuan, tapi S1 tetap disebut
    assert r["ipk"].status == TIDAK_SESUAI and r["usia"].status == TIDAK_SESUAI
    assert r["ekonomi"].status == TIDAK_SESUAI


def test_unknown_when_profile_empty():
    r = by_key(analyze(StudentProfile(), chunks())[0])
    assert all(c.status == BELUM_DIKETAHUI for c in r.values())


def test_prerequisite_level_not_counted_as_target():
    r = by_key(analyze(StudentProfile(jenjang="S1"), chunks("Pendaftar bergelar S1 untuk program magister S2."))[0])
    assert r["jenjang"].requirement.endswith("S2") and r["jenjang"].status == TIDAK_SESUAI


def test_ipk_ranges_ambiguous_and_economic_multi_path():
    t = "IPK minimal 3,00 untuk jalur reguler dan IPK minimal 3,50 untuk jalur prestasi. Jalur afirmasi bagi yang kurang mampu."
    r = by_key(analyze(StudentProfile(ipk=3.2, kondisi_ekonomi="Mampu"), chunks(t))[0])
    assert r["ipk"].status == BELUM_DIKETAHUI
    assert r["ekonomi"].status == BELUM_DIKETAHUI


def test_semester_rule():
    t = "Mahasiswa aktif semester 3 sampai 6 dapat mendaftar."
    assert by_key(analyze(StudentProfile(semester=4), chunks(t))[0])["semester"].status == SESUAI
    assert by_key(analyze(StudentProfile(semester=8), chunks(t))[0])["semester"].status == TIDAK_SESUAI


def test_checklist_has_docs_and_followups():
    p = StudentProfile(jenjang="S2")
    crit, _ = analyze(p, chunks())
    items = build_checklist(crit, chunks())
    texts = " ".join(i["text"] for i in items)
    assert "KTP" in texts and "Transkrip" in texts and "Tinjau ulang" in texts and "Lengkapi/cek" in texts
    assert any(i["source"] == "alfa.pdf, hlm. 3" for i in items if i["type"] == "dokumen")


def test_agent_end_to_end_with_llm(loaded):
    llm = FakeLLM("## Ringkasan\nOke")
    agent = ScholarshipAgent(loaded.retriever, llm, loaded.settings)
    profile = StudentProfile(jenjang="S1", status_pendidikan="Calon mahasiswa", ipk=3.4, bidang_studi="Teknik")
    res = agent.run(profile, "beasiswa S1 untuk calon mahasiswa", max_programs=2)
    assert res.used_llm and res.narrative.startswith("## Ringkasan")
    names = [p.name for p in res.programs]
    assert "Beasiswa Alfa" in names
    alfa = next(p for p in res.programs if p.name == "Beasiswa Alfa")
    assert alfa.counts[SESUAI] >= 2 and alfa.sources and alfa.checklist
    assert "persen" not in alfa.label.lower() and "%" not in alfa.label
    sent = llm.calls[0][-1]["content"]
    assert "Beasiswa Alfa" in sent and "IPK" in sent


def test_agent_fallback_and_empty_kb(svc, loaded):
    agent = ScholarshipAgent(loaded.retriever, DownLLM(), loaded.settings)
    res = agent.run(StudentProfile(jenjang="S1"), "")
    assert not res.used_llm and "Mode tanpa LLM" in res.notice and res.programs
    assert "## Rekomendasi per program" in res.narrative


def test_agent_reports_progress_and_metadata(loaded):
    steps = []
    agent = ScholarshipAgent(loaded.retriever, FakeLLM("## Ringkasan\nOke"), loaded.settings)
    res = agent.run(StudentProfile(jenjang="S1"), "beasiswa", 2, progress=lambda m, f: steps.append((m, f)))
    fr = [f for _, f in steps]
    assert fr == sorted(fr) and fr[-1] == 1.0 and any("Menganalisis" in m for m, _ in steps)
    alfa = next(p for p in res.programs if p.name == "Beasiswa Alfa")
    assert alfa.categories == ["Pedoman resmi"] and alfa.years == [2025]


def test_agent_llm_error_keeps_rule_based(loaded):
    from rag.llm import LLMUnavailable

    class Rate:
        def complete(self, messages, temperature=None, max_tokens=None):
            raise LLMUnavailable("Kuota habis", "RATE_LIMITED", "Tunggu")

    res = ScholarshipAgent(loaded.retriever, Rate(), loaded.settings).run(StudentProfile(jenjang="S1", ipk=3.5), "beasiswa")
    assert res.error_code == "RATE_LIMITED" and "RATE LIMITED" in res.notice and not res.used_llm
    assert res.programs and res.programs[0].criteria
