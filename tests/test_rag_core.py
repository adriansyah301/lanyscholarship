import pytest

from core.types import Chunk
from rag.chunker import split_text
from rag.keyword import BM25Index, tokenize
from rag.loader import PDFError, clean_text, extract_pages
from rag.retriever import rrf_fuse
from services.documents import DocumentError


def _c(i, text, name="X"):
    return Chunk(f"c{i}", text, "d", "f.pdf", name, "Lainnya", 2025, 1, i)


def test_clean_text_joins_hyphenation():
    assert clean_text("pen-\ndaftaran   beasiswa") == "pendaftaran beasiswa"


def test_chunker_respects_size_and_overlap():
    text = " ".join(f"Kalimat nomor {i} berisi informasi beasiswa." for i in range(60))
    chunks = split_text(text, 300, 80)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    assert any(chunks[i][-30:].strip() in chunks[i + 1] for i in range(len(chunks) - 1))


def test_chunker_long_sentence_hard_split():
    assert all(len(c) <= 100 for c in split_text("a" * 450, 100, 10))


def test_bm25_ranks_relevant_first_and_filters():
    chunks = [_c(1, "syarat IPK minimal tiga koma nol", "A"), _c(2, "jadwal pendaftaran dibuka Maret", "B"),
              _c(3, "dokumen KTP dan KK", "A")]
    idx = BM25Index(chunks)
    assert idx.search("IPK minimal", 3)[0][0].chunk_id == "c1"
    only_b = idx.search("pendaftaran IPK", 3, where={"scholarship_name": "B"})
    assert [c.chunk_id for c, _ in only_b] == ["c2"]
    assert idx.search("kata tidak ada", 3) == []
    assert "dan" not in tokenize("syarat dan dokumen")


def test_rrf_fusion_prefers_items_in_both_lists():
    a, b, c = _c(1, "a"), _c(2, "b"), _c(3, "c")
    fused = rrf_fuse([[a, b], [c, b]], k=60)
    assert fused[0][0].chunk_id == "c2"


def test_extract_pages_and_invalid_pdf(tmp_path, pdf_bytes):
    p = tmp_path / "t.pdf"
    p.write_bytes(pdf_bytes["alfa"])
    pages = extract_pages(p)
    assert [n for n, _ in pages] == [1, 2] and "IPK minimal" in pages[0][1]
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 rusak")
    with pytest.raises(PDFError):
        extract_pages(bad)


def test_document_lifecycle(svc, pdf_bytes):
    d = svc.documents
    rec = d.add_pdf(pdf_bytes["alfa"], "alfa.pdf", "Beasiswa Alfa", "Pedoman resmi", 2025)
    assert rec.status == "indexed" and rec.pages == 2 and rec.chunks >= 2
    assert svc.store.count() == rec.chunks
    with pytest.raises(DocumentError, match="duplikat"):
        d.add_pdf(pdf_bytes["alfa"], "salinan.pdf")
    with pytest.raises(DocumentError, match="bukan PDF"):
        d.add_pdf(b"hello", "x.pdf")
    d.index_document(rec.doc_id)  # reindex tidak menggandakan vektor
    assert svc.store.count() == rec.chunks
    d.update_metadata(rec.doc_id, "Alfa Baru", "Kriteria penerima", 2026)
    assert svc.store.all_chunks()[0].scholarship_name == "Alfa Baru"
    assert d.scholarship_names() == ["Alfa Baru"]
    d.delete(rec.doc_id)
    assert svc.store.count() == 0 and d.list_documents() == []
    assert not d.file_path(rec.doc_id).exists()


def test_reset_knowledge_base_then_reindex(loaded):
    loaded.documents.reset_knowledge_base()
    assert loaded.store.count() == 0
    assert all(r.status == "pending" for r in loaded.documents.list_documents())
    assert loaded.documents.reindex_all() == 2 and loaded.store.count() > 0


def test_retriever_methods_and_filter(loaded):
    r = loaded.retriever
    for method in ("semantic", "keyword", "hybrid"):
        hits = r.search("IPK minimal beasiswa", method=method, k=3)
        assert hits and hits[0].rank == 1 and hits[0].method == method
    only_beta = r.search("persyaratan IPK", "hybrid", k=5, filters={"scholarship_name": "Beasiswa Beta"})
    assert only_beta and all(h.chunk.scholarship_name == "Beasiswa Beta" for h in only_beta)
    with pytest.raises(ValueError):
        r.search("x", method="aneh")
    assert r.search("", "hybrid") == []


def test_keyword_index_refreshes_after_delete(loaded):
    before = loaded.retriever.search("IELTS esai", "keyword", k=3)
    assert before
    beta = next(d for d in loaded.documents.list_documents() if d.filename == "beta.pdf")
    loaded.documents.delete(beta.doc_id)
    assert loaded.retriever.search("IELTS esai", "keyword", k=3) == []


def test_failed_reindex_keeps_existing_vectors(loaded):
    before = loaded.store.count()
    rec = next(d for d in loaded.documents.list_documents() if d.filename == "alfa.pdf")

    class Boom:
        name = "boom"
        def encode(self, texts):
            raise RuntimeError("embedding gagal")

    good = loaded.documents.embedder
    loaded.documents.embedder = Boom()
    out = loaded.documents.index_document(rec.doc_id)
    loaded.documents.embedder = good
    assert out.status == "failed" and "embedding gagal" in out.error
    assert loaded.store.count() == before          # data lama tidak hilang


def test_index_progress_is_reported(svc, pdf_bytes):
    seen = []
    rec = svc.documents.add_pdf(pdf_bytes["alfa"], "alfa.pdf")
    svc.documents.index_document(rec.doc_id, progress=lambda f, m: seen.append((f, m)))
    assert seen[0][0] < seen[-1][0] == 1.0 and any("Embedding" in m for _, m in seen)
