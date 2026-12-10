import pandas as pd
import streamlit as st

from ui.components import badge, get_services, html_block, metric_card, page_header, require_kb, section_header

svc = get_services()
page_header("Knowledge Base", "Isi basis pengetahuan dan proses retrieval, langsung dari ChromaDB aktif.", "📚")

try:
    n_chunks, db_ok = svc.store.count(), True
except Exception:  # noqa: BLE001
    n_chunks, db_ok = 0, False
s = svc.documents.stats()
m1, m2, m3, m4 = st.columns(4)
with m1:
    metric_card("Dokumen ter-index", s["indexed"], accent="#5146E5")
with m2:
    metric_card("Total chunk", n_chunks, accent="#3B82F6")
with m3:
    metric_card("Program beasiswa", s["scholarships"], accent="#22D3EE")
with m4:
    metric_card("Vector DB", "ONLINE" if db_ok else "ERROR", "ChromaDB persisten", "#22C55E" if db_ok else "#EF4444")
html_block(f'<div class="lany-card"><span class="lany-chip">Embedding: <b>{svc.embedder.name}</b></span>'
           f'<span class="lany-chip">Koleksi: <b>{svc.settings.collection_name}</b></span>'
           f'<span class="lany-chip">Chunk {svc.settings.chunk_size}/{svc.settings.chunk_overlap}</span>'
           f'<span class="lany-chip">Metrik: cosine</span></div>')
if not require_kb(svc):
    st.stop()

recs = [d for d in svc.documents.list_documents() if d.status == "indexed"]
programs: dict[str, dict] = {}
for d in recs:
    g = programs.setdefault(d.scholarship_name, {"Dokumen": 0, "Chunk": 0, "Tahun": set(), "Kategori": set()})
    g["Dokumen"] += 1
    g["Chunk"] += d.chunks
    g["Tahun"].add(d.year or "-")
    g["Kategori"].add(d.category)

tab_prog, tab_search, tab_inspect, tab_browse = st.tabs(["Program", "Cari chunk", "Inspektur retrieval", "Jelajahi dokumen"])

with tab_prog:
    st.dataframe(pd.DataFrame([{"Beasiswa": k, "Dokumen": v["Dokumen"], "Chunk": v["Chunk"],
                                "Tahun": ", ".join(map(str, sorted(v["Tahun"], key=str))),
                                "Kategori": ", ".join(sorted(v["Kategori"]))} for k, v in programs.items()]),
                 width="stretch", hide_index=True)

with tab_search:
    f1, f2, f3 = st.columns([3, 2, 2])
    text = f1.text_input("Cari teks dalam chunk", placeholder="mis. IPK minimal")
    docs_sel = f2.multiselect("Filter dokumen", [d.filename for d in recs])
    cats_sel = f3.multiselect("Filter kategori", sorted({d.category for d in recs}))
    chunks = svc.store.all_chunks()
    if docs_sel:
        chunks = [c for c in chunks if c.filename in docs_sel]
    if cats_sel:
        chunks = [c for c in chunks if c.category in cats_sel]
    if text.strip():
        chunks = [c for c in chunks if text.strip().lower() in c.text.lower()]
    st.caption(f"{len(chunks)} chunk cocok (menampilkan maksimal 40)")
    for c in chunks[:40]:
        with st.expander(f"{c.filename} · hlm. {c.page} · chunk {c.chunk_index}"):
            html_block(f'<span class="lany-chip">{c.scholarship_name}</span><span class="lany-chip">{c.category}</span>'
                       f'<span class="lany-chip">Tahun {c.year or "-"}</span><span class="lany-chip">{c.chunk_id}</span>')
            st.write(c.text)

with tab_inspect:
    q = st.text_input("Kueri uji", placeholder="mis. IPK minimal penerima beasiswa", key="kb_q")
    c1, c2, c3 = st.columns(3)
    method = c1.selectbox("Metode", ["hybrid", "semantic", "keyword"])
    k = c2.slider("Top-K", 1, 15, svc.settings.top_k)
    prog = c3.selectbox("Program", ["Semua"] + sorted(programs))
    if q:
        with st.spinner("Mengambil dari ChromaDB…"):
            hits = svc.retriever.search(q, method, k, None if prog == "Semua" else {"scholarship_name": prog})
        if not hits:
            st.warning("Tidak ada hasil.")
        for h in hits:
            c = h.chunk
            with st.expander(f"#{h.rank} · {c.filename} · hlm. {c.page} · skor {h.score:.4f}"):
                st.caption(f"{c.scholarship_name} · {c.category} · {c.year or '-'} · metode {h.method}")
                st.write(c.text)

with tab_browse:
    pick = st.selectbox("Dokumen", [d.filename for d in recs])
    doc = next(d for d in recs if d.filename == pick)
    dchunks = svc.store.all_chunks({"doc_id": doc.doc_id})
    if dchunks:
        page = st.number_input("Halaman", min(c.page for c in dchunks), max(c.page for c in dchunks), min(c.page for c in dchunks))
        for c in [c for c in dchunks if c.page == page]:
            st.markdown(f"**Chunk {c.chunk_index}** · `{c.chunk_id}`")
            st.write(c.text)
