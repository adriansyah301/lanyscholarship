import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["LANY_TEST_MODE"] = "1"

from core.config import Settings  # noqa: E402
from rag.embedder import HashEmbedder  # noqa: E402
from rag.llm import LLMUnavailable  # noqa: E402
from services.container import build_services  # noqa: E402

PAGE_1 = """Beasiswa Alfa 2025
Persyaratan umum: pendaftar adalah calon mahasiswa jenjang S1 dari keluarga kurang mampu secara ekonomi.
IPK minimal 3,00 pada skala 4,00. Usia maksimal 24 (dua puluh empat) tahun.
Dokumen yang harus disiapkan: KTP, Kartu Keluarga, transkrip nilai, dan surat keterangan tidak mampu."""

PAGE_2 = """Tahapan seleksi Beasiswa Alfa: pendaftaran daring, verifikasi berkas, wawancara, dan pengumuman.
Prestasi akademik dan non-akademik menjadi bahan pertimbangan tambahan."""

BETA = """Beasiswa Beta Magister
Beasiswa ini untuk mahasiswa jenjang S2 bidang teknologi dan sains.
IPK minimal 3,25. Pendaftar wajib melampirkan esai, surat rekomendasi, dan sertifikat IELTS."""


def make_pdf(path: Path, pages: list[str]) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 555, 800), text, fontsize=11)
    doc.save(str(path))
    doc.close()
    return path.read_bytes()


class FakeLLM:
    def __init__(self, reply="**Berdasarkan dokumen:**\n- IPK minimal 3,00 [S1]"):
        self.reply, self.calls = reply, []

    def chat(self, messages, temperature=None, max_tokens=1400):
        self.calls.append(messages)
        return self.reply


class DownLLM:
    def chat(self, messages, temperature=None, max_tokens=1400):
        raise LLMUnavailable("GROQ_API_KEY belum diatur di file .env.")


@pytest.fixture
def settings():
    return Settings(top_k=3, candidate_pool=10, chunk_size=500, chunk_overlap=80)


@pytest.fixture
def svc(tmp_path, settings):
    return build_services(settings, embedder=HashEmbedder(), llm=FakeLLM(), base_dir=tmp_path)


@pytest.fixture
def pdf_bytes(tmp_path):
    return {
        "alfa": make_pdf(tmp_path / "alfa.pdf", [PAGE_1, PAGE_2]),
        "beta": make_pdf(tmp_path / "beta.pdf", [BETA]),
    }


@pytest.fixture
def loaded(svc, pdf_bytes):
    svc.documents.add_pdf(pdf_bytes["alfa"], "alfa.pdf", "Beasiswa Alfa", "Pedoman resmi", 2025)
    svc.documents.add_pdf(pdf_bytes["beta"], "beta.pdf", "Beasiswa Beta", "Persyaratan pendaftaran", 2025)
    return svc
