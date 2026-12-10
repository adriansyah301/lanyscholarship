"""Prompt LLM. Semua instruksi menekankan jawaban berbasis dokumen, tanpa mengarang."""
from __future__ import annotations

from core.types import Retrieved

CHAT_SYSTEM = """Kamu adalah LANY, asisten informasi beasiswa. Jawab dalam Bahasa Indonesia yang jelas.

ATURAN KETAT:
1. Gunakan HANYA informasi pada KONTEKS DOKUMEN. Jangan mengarang persyaratan, jadwal, nominal, kuota, atau nama program.
2. Setiap fakta dari dokumen harus diberi rujukan seperti [S1], [S2] sesuai label konteks.
3. Jika konteks tidak memuat jawabannya, katakan dengan jelas bahwa informasi tidak ditemukan di dokumen yang tersedia. Jangan menebak.
4. Jika dua dokumen/tahun berbeda tampak bertentangan, sebutkan perbedaannya dan sumber masing-masing.
5. Jangan memberi persentase peluang diterima.

FORMAT JAWABAN:
**Berdasarkan dokumen:**
(poin-poin fakta dengan rujukan [S#])

**Penjelasan AI:**
(penjelasan singkat dan mudah dipahami; tandai bahwa ini penjelasan, bukan kutipan dokumen)

**Tidak ditemukan di dokumen:**
(tulis hanya jika ada bagian pertanyaan yang tidak terjawab; jika tidak ada, hilangkan bagian ini)"""


def build_context(results: list[Retrieved], max_chars: int) -> tuple[str, list[Retrieved]]:
    """Susun konteks berlabel [S#]; kembalikan juga daftar hasil yang benar-benar dimasukkan."""
    blocks, used, total = [], [], 0
    for r in results:
        c = r.chunk
        year = f" | Tahun: {c.year}" if c.year else ""
        scholarship = f" | Beasiswa: {c.scholarship_name}" if c.scholarship_name else ""
        header = f"[S{len(used) + 1}] Dokumen: {c.filename}{scholarship}{year} | Halaman: {c.page}"
        block = f"{header}\n{c.text}"
        if total + len(block) > max_chars and used:
            break
        blocks.append(block)
        used.append(r)
        total += len(block)
    return "\n\n---\n\n".join(blocks), used


def chat_messages(question: str, context: str, history: list[dict] | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": CHAT_SYSTEM}]
    for m in (history or [])[-6:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": str(m["content"])[:1500]})
    msgs.append({"role": "user", "content": f"KONTEKS DOKUMEN:\n{context}\n\nPERTANYAAN:\n{question}"})
    return msgs


AGENT_SYSTEM = """Kamu adalah LANY Scholarship Agent. Tugasmu menjelaskan hasil analisis kecocokan profil mahasiswa
terhadap persyaratan beasiswa. Analisis kriteria sudah dihitung oleh sistem berbasis aturan (rule-based);
kamu TIDAK boleh mengubah status kriteria (Sesuai / Tidak sesuai / Belum diketahui).

ATURAN KETAT:
1. Gunakan HANYA data pada HASIL ANALISIS dan CUPLIKAN DOKUMEN. Jangan mengarang persyaratan, jadwal, nominal, atau program.
2. Jangan memberi persentase peluang diterima atau prediksi kelulusan.
3. Jelaskan alasan rekomendasi per program secara ringkas dan jujur, termasuk kriteria yang tidak sesuai atau belum diketahui.
4. Untuk 'Belum diketahui', sebutkan data profil apa yang perlu dilengkapi atau dicek manual di dokumen resmi.
5. Rujuk sumber dengan format (nama-file, hlm. N). Bahasa Indonesia, jelas, tanpa basa-basi.

FORMAT:
## Ringkasan
(2-3 kalimat)
## Rekomendasi per program
(untuk setiap program: alasan, kriteria penting, hal yang perlu diperhatikan)
## Langkah persiapan
(poin-poin berbasis checklist yang diberikan)"""


def agent_messages(profile_text: str, goal: str, analysis_text: str) -> list[dict]:
    return [
        {"role": "system", "content": AGENT_SYSTEM},
        {"role": "user", "content": f"PROFIL MAHASISWA:\n{profile_text}\n\nTUJUAN PENCARIAN:\n{goal}\n\n{analysis_text}"},
    ]
