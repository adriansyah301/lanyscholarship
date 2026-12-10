import streamlit as st

from ui.components import (connection_status, get_services, greeting, hero, html_block, metric_card, modern_card,
                           section_header)

svc = get_services()
profile = svc.profiles.load()
stats = svc.documents.stats()

hero(greeting(profile.nama.strip()),
     'Temukan Peluang <span>Beasiswa</span> yang Tepat',
     "LANY menjawab pertanyaan beasiswa dan mencocokkan profil Anda dengan persyaratan — semuanya berdasarkan "
     "dokumen resmi yang dapat ditelusuri sumbernya.")
c1, c2, c3 = st.columns([1, 1, 2])
c1.page_link("views/chat.py", label="Tanya Chat AI", icon=":material/forum:")
c2.page_link("views/agent.py", label="Cari Beasiswa", icon=":material/search:")

section_header("Ringkasan sistem")
m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("Dokumen ter-index", stats["indexed"], f"{stats['documents']} terdaftar", "#5146E5")
with m2:
    metric_card("Total chunk", stats["chunks"], "potongan teks di ChromaDB", "#3B82F6")
with m3:
    metric_card("Program beasiswa", stats["scholarships"], "terdeteksi dari metadata dokumen", "#22D3EE")
with m4:
    metric_card("Riwayat chat", len(svc.history.sessions()), "percakapan tersimpan", "#A78BFA")

st.write("")
connection_status(svc)
if stats["failed"]:
    st.warning(f"{stats['failed']} dokumen gagal di-index. Buka Manajemen Dokumen untuk melihat penyebabnya.")

section_header("Fitur utama")
cards = [
    ("🤖", "AI Scholarship Assistant", "Tanya persyaratan, tahapan, dan ketentuan beasiswa. Jawaban disertai sumber dan halaman.",
     "views/chat.py", "Mulai bertanya"),
    ("🎯", "Scholarship Matching", "Cocokkan profil dengan kriteria tiap program: Sesuai, Tidak sesuai, atau Belum diketahui.",
     "views/agent.py", "Analisis profil"),
    ("📚", "Knowledge Base", "Telusuri chunk, metadata, dan proses retrieval (peringkat serta skor) secara transparan.",
     "views/knowledge_base.py", "Buka Knowledge Base"),
    ("📊", "RAG Evaluation", "Bandingkan Semantic, Keyword, dan Hybrid dengan Hit Rate, Precision, Recall, dan MRR.",
     "views/evaluation.py", "Buka evaluasi"),
]
for row in (cards[:2], cards[2:]):
    cols = st.columns(2)
    for col, (icon, title, body, page, label) in zip(cols, row):
        with col:
            modern_card(title, body, icon)
            st.page_link(page, label=label, icon=":material/arrow_forward:")

st.write("")
html_block('<div class="lany-card" style="border-left:5px solid #22D3EE"><b>Prinsip LANY</b><p>Jawaban hanya berasal dari dokumen yang Anda unggah. '
           'LANY tidak memberi persentase peluang diterima. Selalu verifikasi persyaratan, jadwal, dan nominal pada pengumuman resmi penyelenggara.</p></div>')
