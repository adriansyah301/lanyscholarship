# LANY — Scholarship Intelligence Platform

**Implementasi Retrieval-Augmented Generation (RAG) pada Sistem Informasi Rekomendasi Beasiswa Berbasis Large Language Model (LLM)**

LANY menjawab pertanyaan beasiswa dan menganalisis kecocokan profil mahasiswa **hanya berdasarkan dokumen PDF resmi**
yang Anda unggah, dengan sumber (nama file + halaman) yang dapat diperiksa.

## Menjalankan (Windows, Python 3.12)
```powershell
.\setup.ps1          # sekali saja: venv + dependensi + .env
# isi GROQ_API_KEY di file .env
.\run_app.ps1        # atau: python -m streamlit run app.py
```
Kunjungan pertama membutuhkan internet untuk mengunduh model embedding multilingual
(`paraphrase-multilingual-MiniLM-L12-v2`). Tanpa `GROQ_API_KEY`, LANY tetap berjalan dalam mode tanpa LLM
(cuplikan dokumen + analisis rule-based).

## Alur data
`PDF resmi → ekstraksi teks per halaman (PyMuPDF) → pembersihan → chunking (overlap) → embedding → ChromaDB → retrieval`

Metadata tiap chunk: nama dokumen, nama beasiswa, kategori, tahun, halaman, indeks chunk.

## Fitur
| Halaman | Fungsi |
|---|---|
| Home | Ringkasan sistem dan status kesiapan |
| Chat AI Beasiswa | Tanya-jawab RAG; jawaban dipisah *Berdasarkan dokumen* vs *Penjelasan AI*; sumber `[S#]` ditampilkan |
| AI Scholarship Agent | Retrieval kandidat program → rule-based eligibility → narasi LLM → checklist persiapan |
| Profil Mahasiswa | Input profil (semua opsional) |
| Knowledge Base | Statistik, inspektur retrieval (peringkat & skor), penjelajah chunk |
| Manajemen Dokumen | Unggah, validasi, deteksi duplikat, edit metadata, index ulang, hapus |
| Riwayat Chat | Lanjutkan, ekspor, hapus |
| Evaluasi RAG | Hit Rate@K, Precision@K, Recall@K, MRR untuk semantic / keyword / hybrid |
| Pengaturan | Model, Top-K, chunking, RRF, tes koneksi, reset Knowledge Base |

## Metode retrieval
- **Semantic**: embedding multilingual + ChromaDB (cosine).
- **Keyword**: BM25 (implementasi sendiri, `rag/keyword.py`).
- **Hybrid**: gabungan keduanya dengan **Reciprocal Rank Fusion** (`skor = Σ 1/(k + rank)`, k=60).

## Rule-Based Eligibility Matching (`agent/eligibility.py`)
Persyaratan diekstrak dari teks hasil retrieval dengan pola (regex), lalu dibandingkan dengan profil. Kriteria yang didukung:
jenjang, status pendidikan, IPK minimal, semester, usia maksimal, kondisi ekonomi, prestasi, bidang studi.
Setiap kriteria berstatus **Sesuai / Tidak sesuai / Belum diketahui**, lengkap dengan kutipan bukti (file + halaman).
LLM hanya menjelaskan hasil — **tidak mengubah status**. Tidak ada persentase peluang diterima atau model prediksi kelulusan.

**Keterbatasan yang perlu dicantumkan di skripsi:** ekstraksi berbasis pola dapat melewatkan kalimat dengan redaksi
berbeda atau salah menafsirkan dokumen yang memuat banyak jalur seleksi. Karena itu kriteria yang tidak terdeteksi
ditandai terpisah dan pengguna selalu diminta memverifikasi pada dokumen resmi.

## Evaluasi untuk skripsi
1. Unggah dokumen resmi beasiswa.
2. Buka **Evaluasi RAG → Dataset**; tambahkan pertanyaan dan pilih dokumen (serta halaman) yang benar-benar memuat jawaban.
3. Centang *terverifikasi* hanya setelah memeriksa PDF secara manual. **Hanya item terverifikasi yang dievaluasi.**
4. Jalankan evaluasi. Hasil (JSON) tersimpan di `data/evaluation/results/` beserta model embedding dan parameter chunking.

Definisi metrik ada di `evaluation/metrics.py`. Dataset awal sengaja **kosong**: tidak ada angka atau ground truth buatan.

## Struktur
```
app.py                 navigasi Streamlit
core/                  config, tipe data
rag/                   loader, chunker, embedder, vector_store, keyword, retriever, llm, prompts, pipeline
agent/                 eligibility (rule-based), scholarship_agent
services/              documents, history, profile, container
evaluation/            metrics, dataset, runner
views/                 halaman Streamlit
ui/                    komponen UI
tests/                 pytest (core, agent, evaluasi, smoke UI)
```

## Pengujian
```powershell
python -m pytest -q
```
Tes memakai `LANY_TEST_MODE=1` (HashEmbedder offline). Mode ini **hanya untuk pengujian**; jangan dipakai untuk evaluasi skripsi.

# LANY — Scholarship Intelligence Platform

**Implementasi Retrieval-Augmented Generation (RAG) pada Sistem Informasi Rekomendasi Beasiswa Berbasis Large Language Model (LLM)**

LANY menjawab pertanyaan beasiswa dan menganalisis kecocokan profil mahasiswa **hanya berdasarkan dokumen PDF resmi**
yang Anda unggah, dengan sumber (nama file + halaman) yang dapat diperiksa.

## Menjalankan (Windows, Python 3.12)
```powershell
.\setup.ps1          # sekali saja: venv + dependensi + .env
# isi GROQ_API_KEY di file .env
.\run_app.ps1        # atau: python -m streamlit run app.py
```
Kunjungan pertama membutuhkan internet untuk mengunduh model embedding multilingual
(`paraphrase-multilingual-MiniLM-L12-v2`). Tanpa `GROQ_API_KEY`, LANY tetap berjalan dalam mode tanpa LLM
(cuplikan dokumen + analisis rule-based).

## Alur data
`PDF resmi → ekstraksi teks per halaman (PyMuPDF) → pembersihan → chunking (overlap) → embedding → ChromaDB → retrieval`

Metadata tiap chunk: nama dokumen, nama beasiswa, kategori, tahun, halaman, indeks chunk.

## Fitur
| Halaman | Fungsi |
|---|---|
| Home | Ringkasan sistem dan status kesiapan |
| Chat AI Beasiswa | Tanya-jawab RAG; jawaban dipisah *Berdasarkan dokumen* vs *Penjelasan AI*; sumber `[S#]` ditampilkan |
| AI Scholarship Agent | Retrieval kandidat program → rule-based eligibility → narasi LLM → checklist persiapan |
| Profil Mahasiswa | Input profil (semua opsional) |
| Knowledge Base | Statistik, inspektur retrieval (peringkat & skor), penjelajah chunk |
| Manajemen Dokumen | Unggah, validasi, deteksi duplikat, edit metadata, index ulang, hapus |
| Riwayat Chat | Lanjutkan, ekspor, hapus |
| Evaluasi RAG | Hit Rate@K, Precision@K, Recall@K, MRR untuk semantic / keyword / hybrid |
| Pengaturan | Model, Top-K, chunking, RRF, tes koneksi, reset Knowledge Base |

## Metode retrieval
- **Semantic**: embedding multilingual + ChromaDB (cosine).
- **Keyword**: BM25 (implementasi sendiri, `rag/keyword.py`).
- **Hybrid**: gabungan keduanya dengan **Reciprocal Rank Fusion** (`skor = Σ 1/(k + rank)`, k=60).

## Rule-Based Eligibility Matching (`agent/eligibility.py`)
Persyaratan diekstrak dari teks hasil retrieval dengan pola (regex), lalu dibandingkan dengan profil. Kriteria yang didukung:
jenjang, status pendidikan, IPK minimal, semester, usia maksimal, kondisi ekonomi, prestasi, bidang studi.
Setiap kriteria berstatus **Sesuai / Tidak sesuai / Belum diketahui**, lengkap dengan kutipan bukti (file + halaman).
LLM hanya menjelaskan hasil — **tidak mengubah status**. Tidak ada persentase peluang diterima atau model prediksi kelulusan.

**Keterbatasan yang perlu dicantumkan di skripsi:** ekstraksi berbasis pola dapat melewatkan kalimat dengan redaksi
berbeda atau salah menafsirkan dokumen yang memuat banyak jalur seleksi. Karena itu kriteria yang tidak terdeteksi
ditandai terpisah dan pengguna selalu diminta memverifikasi pada dokumen resmi.

## Evaluasi untuk skripsi
1. Unggah dokumen resmi beasiswa.
2. Buka **Evaluasi RAG → Dataset**; tambahkan pertanyaan dan pilih dokumen (serta halaman) yang benar-benar memuat jawaban.
3. Centang *terverifikasi* hanya setelah memeriksa PDF secara manual. **Hanya item terverifikasi yang dievaluasi.**
4. Jalankan evaluasi. Hasil (JSON) tersimpan di `data/evaluation/results/` beserta model embedding dan parameter chunking.

Definisi metrik ada di `evaluation/metrics.py`. Dataset awal sengaja **kosong**: tidak ada angka atau ground truth buatan.

## Struktur
```
app.py                 navigasi Streamlit
core/                  config, tipe data
rag/                   loader, chunker, embedder, vector_store, keyword, retriever, llm, prompts, pipeline
agent/                 eligibility (rule-based), scholarship_agent
services/              documents, history, profile, container
evaluation/            metrics, dataset, runner
views/                 halaman Streamlit
ui/                    komponen UI
tests/                 pytest (core, agent, evaluasi, smoke UI, skrip model_test)
model_test.py          pengujian model (embedding, LLM, retrieval, RAG, agent) + laporan
```

## Pengujian
```powershell
python -m pytest -q
```
Tes memakai `LANY_TEST_MODE=1` (HashEmbedder offline). Mode ini **hanya untuk pengujian**; jangan dipakai untuk evaluasi skripsi.

## Pengujian model (`model_test.py`)
Skrip CLI untuk menguji model yang dipakai LANY dan menyimpan laporan JSON + Markdown di `data/evaluation/results/`
(`model_test_<waktu>.json|.md`).

```powershell
.\run_model_test.ps1                              # semua suite dengan model aktif
.\run_model_test.ps1 --suites embedding,retrieval
.\run_model_test.ps1 --all-models                 # bandingkan semua model di GROQ_MODELS
.\run_model_test.ps1 --models llama-3.3-70b-versatile,openai/gpt-oss-20b
.\run_model_test.ps1 --min-hit 0.8 --ks 1,3,5     # ambang Hit Rate opsional
.\run_model_test.ps1 --demo                       # uji skrip offline (BUKAN untuk skripsi)
```
| Suite | Yang diuji |
|---|---|
| `env` | versi Python, paket, API key (disamarkan), isi Knowledge Base, dataset terverifikasi |
| `embedding` | dimensi, normalisasi, determinisme, kemiripan semantik ID & lintas bahasa, kecepatan |
| `llm` | koneksi, fakta dari konteks + sitasi `[S#]`, menolak menebak, tanpa persentase peluang, latensi |
| `retrieval` | uji mandiri (kesehatan indeks) + evaluasi dataset terverifikasi (Hit/Precision/Recall/MRR, 3 metode) |
| `rag` | sitasi, ketepatan sumber terhadap ground truth, penolakan pertanyaan di luar domain |
| `agent` | regresi rule-based eligibility |

Catatan: angka skripsi hanya berasal dari **evaluasi dataset terverifikasi**. Uji mandiri hanya diagnostik indeks;
metrik RAG berbasis sitasi tidak menilai kebenaran isi jawaban. LLM bersifat probabilistik, jadi ulangi tes sebelum
menyimpulkan perbedaan antar model. Kode keluar 1 bila ada tes `FAIL`.
