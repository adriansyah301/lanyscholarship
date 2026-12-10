import streamlit as st

from core.config import DOCUMENT_CATEGORIES
from services.documents import DocumentError
from ui.components import (document_card, empty_state, get_services, human_size, metric_card, page_header, section_header)

svc = get_services()
page_header("Manajemen Dokumen", "Unggah PDF resmi. Teks diekstrak, dipotong (chunking), di-embedding, lalu disimpan ke ChromaDB.", "🗂️")

docs = svc.documents.list_documents()
m = st.columns(4)
for col, (label, val, acc) in zip(m, [("Dokumen", len(docs), "#5146E5"), ("INDEXED", sum(d.status == "indexed" for d in docs), "#22C55E"),
                                      ("FAILED", sum(d.status == "failed" for d in docs), "#EF4444"),
                                      ("PENDING", sum(d.status in ("pending", "processing") for d in docs), "#F59E0B")]):
    with col:
        metric_card(label, val, accent=acc)

section_header("Unggah dokumen baru")
with st.container(border=True):
    files = st.file_uploader("Seret & lepas PDF di sini (maks. %d MB per file)" % svc.settings.max_upload_mb, type=["pdf"],
                             accept_multiple_files=True)
    if files:
        st.caption(" · ".join(f"{f.name} ({human_size(f.size)})" for f in files))
    c1, c2, c3 = st.columns([3, 2, 1])
    name = c1.text_input("Nama beasiswa", help="Kosongkan untuk memakai nama file. Dokumen dengan nama sama dikelompokkan sebagai satu program.")
    category = c2.selectbox("Kategori", DOCUMENT_CATEGORIES)
    year = c3.number_input("Tahun", 2000, 2100, 2025, 1)
    if st.button("Unggah & index", type="primary", icon=":material/upload_file:", disabled=not files):
        for f in files:
            bar = st.progress(0.0, text=f"{f.name}: memulai…")
            try:
                rec = svc.documents.add_pdf(f.getvalue(), f.name, name, category, int(year),
                                            progress=lambda frac, msg, n=f.name: bar.progress(min(frac, 1.0), text=f"{n}: {msg}"))
                (st.success if rec.status == "indexed" else st.error)(
                    f"{f.name}: " + (f"berhasil — {rec.pages} halaman, {rec.chunks} chunk." if rec.status == "indexed"
                                     else f"gagal di-index — {rec.error}"))
            except DocumentError as exc:
                st.warning(f"{f.name}: {exc}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"{f.name}: kesalahan tak terduga — {exc}")
            bar.empty()

section_header("Daftar dokumen")
docs = svc.documents.list_documents()
if not docs:
    empty_state("Belum ada dokumen", "Unggah PDF pedoman atau persyaratan beasiswa untuk membangun Knowledge Base.", "📄")
    st.stop()

for d in docs:
    document_card(d, human_size(d.size_bytes))
    with st.expander("Kelola"):
        if d.error:
            st.error(d.error)
        with st.form(f"edit_{d.doc_id}"):
            e1, e2, e3 = st.columns([3, 2, 1])
            n = e1.text_input("Nama beasiswa", d.scholarship_name)
            cat = e2.selectbox("Kategori", DOCUMENT_CATEGORIES,
                               index=DOCUMENT_CATEGORIES.index(d.category) if d.category in DOCUMENT_CATEGORIES else len(DOCUMENT_CATEGORIES) - 1)
            y = e3.number_input("Tahun", 0, 2100, d.year, 1)
            if st.form_submit_button("Simpan metadata"):
                svc.documents.update_metadata(d.doc_id, n, cat, int(y))
                st.rerun()
        b1, b2, b3 = st.columns(3)
        if b1.button("Index ulang", key=f"re_{d.doc_id}", icon=":material/refresh:"):
            bar = st.progress(0.0, text="Memulai…")
            out = svc.documents.index_document(d.doc_id, progress=lambda f, msg: bar.progress(min(f, 1.0), text=msg))
            bar.empty()
            (st.success if out.status == "indexed" else st.error)("Index ulang selesai." if out.status == "indexed" else out.error)
        path = svc.documents.file_path(d.doc_id)
        if path.exists():
            b2.download_button("Unduh PDF", path.read_bytes(), d.filename, "application/pdf", key=f"dl_{d.doc_id}", icon=":material/download:")
        with b3.popover("Hapus", icon=":material/delete:"):
            st.write(f"Hapus **{d.filename}** beserta vektornya dari ChromaDB?")
            if st.button("Ya, hapus dokumen", key=f"del_{d.doc_id}", type="primary"):
                svc.documents.delete(d.doc_id)
                st.rerun()
