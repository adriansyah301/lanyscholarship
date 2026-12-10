import json

import pytest

from evaluation.dataset import EvalDataset
from evaluation.metrics import evaluate_ranking
from evaluation.runner import list_results, run_evaluation, save_result
from rag.pipeline import NO_KB_MESSAGE, RAGPipeline
from services.profile import ProfileService
from tests.conftest import DownLLM, FakeLLM


def test_pipeline_answer_with_sources(loaded):
    llm = FakeLLM()
    pipe = RAGPipeline(loaded.retriever, llm, loaded.settings)
    ans = pipe.answer("Berapa IPK minimal Beasiswa Alfa?")
    assert ans.used_llm and ans.sources and ans.cited == [1]
    assert {"filename", "page", "text", "scholarship_name"} <= set(ans.sources[0])
    user_msg = llm.calls[0][-1]["content"]
    assert "[S1]" in user_msg and "KONTEKS DOKUMEN" in user_msg
    assert "Jangan mengarang" in llm.calls[0][0]["content"]


def test_pipeline_empty_kb_and_fallback(svc, loaded):
    empty = RAGPipeline(svc.retriever, FakeLLM(), svc.settings)
    svc.documents.reset_knowledge_base()
    assert empty.answer("apa saja?").answer == NO_KB_MESSAGE
    svc.documents.reindex_all()
    ans = RAGPipeline(svc.retriever, DownLLM(), svc.settings).answer("dokumen apa yang disiapkan?")
    assert not ans.used_llm and "Mode tanpa LLM" in ans.notice and "[S1]" in ans.answer and ans.sources


def test_followup_uses_previous_question_for_retrieval(loaded):
    pipe = RAGPipeline(loaded.retriever, FakeLLM(), loaded.settings)
    hist = [{"role": "user", "content": "Apa syarat IPK Beasiswa Alfa?"}, {"role": "assistant", "content": "ok"}]
    ans = pipe.answer("Dokumennya?", history=hist)
    assert ans.sources


def test_metrics_values():
    gt = [("a.pdf", 1), ("a.pdf", 2)]
    ranking = [("b.pdf", 1), ("a.pdf", 1), ("a.pdf", 5), ("a.pdf", 2)]
    m = evaluate_ranking(ranking, gt, k=3, rank_depth=4)
    assert (m.hit, round(m.precision, 4), m.recall, m.reciprocal_rank) == (1.0, round(1 / 3, 4), 0.5, 0.5)
    m4 = evaluate_ranking(ranking, gt, k=4)
    assert m4.recall == 1.0 and m4.precision == 0.5
    miss = evaluate_ranking([("z.pdf", 1)], gt, k=1)
    assert (miss.hit, miss.precision, miss.recall, miss.reciprocal_rank) == (0, 0, 0, 0)
    doc_level = evaluate_ranking([("a.pdf", 9)], [("a.pdf", None)], k=1)
    assert doc_level.hit == 1.0 and doc_level.recall == 1.0
    with pytest.raises(ValueError):
        evaluate_ranking([], [], k=1)


def test_dataset_only_verified_items_used(tmp_path):
    ds = EvalDataset(tmp_path / "d.json")
    ds.add("Q1?", [{"document": "alfa.pdf", "pages": [1]}], verified=True)
    ds.add("Q2?", [{"document": "alfa.pdf", "pages": [1]}], verified=False)
    ds.add("Q3?", [], verified=True)
    assert [i.question for i in ds.usable()] == ["Q1?"]
    ds.delete(1)
    assert len(ds.load()) == 2


def test_run_evaluation_real_numbers(loaded, tmp_path):
    ds = EvalDataset(tmp_path / "d.json")
    ds.add("Berapa IPK minimal dan usia maksimal pendaftar Beasiswa Alfa?", [{"document": "alfa.pdf", "pages": [1]}], True)
    ds.add("Apa syarat sertifikat IELTS esai surat rekomendasi magister?", [{"document": "beta.pdf"}], True)
    result = run_evaluation(loaded.retriever, ds.usable(), ks=(1, 3))
    assert result["n_questions"] == 2 and set(result["summary"]) == {"semantic", "keyword", "hybrid"}
    s = result["summary"]["hybrid"]["3"]
    assert 0 <= s["hit_rate"] <= 1 and 0 <= s["mrr"] <= 1
    assert result["summary"]["keyword"]["3"]["hit_rate"] == 1.0
    path = save_result(result, tmp_path / "res")
    assert json.loads(path.read_text())["n_questions"] == 2 and list_results(tmp_path / "res") == [path]
    with pytest.raises(ValueError):
        run_evaluation(loaded.retriever, [])


def test_history_and_profile(svc, tmp_path):
    h = svc.history
    sid = h.new_session()
    h.append(sid, "user", "Apa syarat KIP?")
    h.append(sid, "assistant", "Jawaban", sources=[{"filename": "a.pdf", "page": 2}])
    assert h.sessions()[0]["title"].startswith("Apa syarat") and h.sessions()[0]["n_messages"] == 2
    assert "a.pdf hlm. 2" in h.export_markdown(sid)
    h.delete(sid)
    assert h.sessions() == []
    ps = ProfileService(tmp_path / "p.json")
    assert ps.load().is_empty()
    from core.types import StudentProfile
    ps.save(StudentProfile(jenjang="S1", ipk=3.4))
    assert ps.load().ipk == 3.4


def test_profile_validation_and_completeness():
    from core.types import StudentProfile
    from services.profile import completeness, validate_profile
    errs, warns = validate_profile(StudentProfile(ipk=4.5, semester=20, usia=10))
    assert len(errs) == 3
    errs, warns = validate_profile(StudentProfile(status_pendidikan="Calon mahasiswa", semester=3))
    assert not errs and warns
    assert completeness(StudentProfile()) == 0 and completeness(StudentProfile(jenjang="S1", ipk=3.0)) == 0.2


def test_history_search_and_preview(svc):
    h = svc.history
    a = h.new_session(); h.append(a, "user", "Apa syarat IPK KIP Kuliah?"); h.append(a, "assistant", "IPK minimal 3,00")
    b = h.new_session(); h.append(b, "user", "Jadwal pendaftaran"); h.append(b, "assistant", "Maret")
    assert len(h.sessions()) == 2
    found = h.sessions("kip")
    assert [s["id"] for s in found] == [a] and found[0]["preview"].startswith("Apa syarat")
    assert [s["id"] for s in h.sessions("maret")] == [b]   # cari di isi jawaban
    assert h.sessions("tidak ada") == []
