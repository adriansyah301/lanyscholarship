import json

import pandas as pd
import streamlit as st

from core import config
from evaluation.runner import list_results, run_evaluation, save_result
from ui.components import badge, empty_state, get_services, html_block, metric_card, page_header, section_header
from ui.theme import CHART_COLORS

svc = get_services()
page_header("Evaluasi RAG", "Hit Rate@K, Precision@K, Recall@K, dan MRR dari dataset dengan ground truth terverifikasi.", "📊")

if svc.embedder.name.startswith("hash"):
    st.error("Mode uji (HashEmbedder) aktif. Hasil evaluasi TIDAK valid untuk penelitian.")

METHOD_NAMES = {"semantic": "Semantic", "keyword": "Keyword (BM25)", "hybrid": "Hybrid (RRF)"}
METRICS = [("hit_rate", "Hit Rate@K"), ("precision", "Precision@K"), ("recall", "Recall@K"), ("mrr", "MRR")]


def summary_frame(result: dict) -> pd.DataFrame:
    rows = []
    for method, by_k in result["summary"].items():
        for k, m in by_k.items():
            rows.append({"Metode": METHOD_NAMES.get(method, method), "K": int(k),
                         **{label: m[key] for key, label in METRICS}})
    return pd.DataFrame(rows).sort_values(["K", "Metode"])


def show_result(result: dict, prefix: str) -> None:
    st.caption(f"{result['run_at']} · {result['n_questions']} pertanyaan terverifikasi · embedding `{result['embedding_model']}` · "
               f"{result['indexed_chunks']} chunk · chunk {result['settings']['chunk_size']}/{result['settings']['chunk_overlap']}")
    df = summary_frame(result)
    ks_avail = result["ks"]
    k = (st.select_slider("Nilai K", options=ks_avail, value=ks_avail[-1], key=f"k_{prefix}_{result['run_at']}")
         if len(ks_avail) > 1 else ks_avail[0])
    sub = df[df["K"] == k].reset_index(drop=True)
    cols = st.columns(4)
    for col, (_, label) in zip(cols, METRICS):
        best = sub.loc[sub[label].idxmax()]
        with col:
            metric_card(f"{label} terbaik", f"{best[label]:.3f}", f"{best['Metode']}", "#5146E5")
    section_header(f"Perbandingan metode pada K = {k}")
    chart = sub.set_index("Metode")[[l for _, l in METRICS]]
    st.bar_chart(chart, color=CHART_COLORS[:4], stack=False, height=320)
    st.dataframe(sub, hide_index=True, width="stretch", column_config={
        l: st.column_config.ProgressColumn(l, min_value=0.0, max_value=1.0, format="%.3f") for _, l in METRICS})
    section_header("Tren terhadap K")
    st.line_chart(df.pivot(index="K", columns="Metode", values="MRR"), height=220)
    st.caption("Garis menunjukkan MRR tiap metode untuk berbagai K.")
    with st.expander("Detail per pertanyaan"):
        rows = []
        for q in result["per_query"]:
            for method, d in q["methods"].items():
                m = d["metrics"][str(k)]
                rows.append({"ID": q["id"], "Pertanyaan": q["question"], "Metode": METHOD_NAMES.get(method, method), "Hit": m["hit"],
                             "Precision": m["precision"], "Recall": m["recall"], "RR": m["reciprocal_rank"]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


tab_run, tab_data, tab_saved = st.tabs(["Jalankan & hasil", "Dataset", "Hasil tersimpan"])

with tab_data:
    items = svc.dataset.load()
    n_ok = sum(i.verified and bool(i.units()) for i in items)
    c1, c2 = st.columns(2)
    with c1:
        metric_card("Pertanyaan", len(items), accent="#5146E5")
    with c2:
        metric_card("Terverifikasi (dipakai)", n_ok, accent="#22C55E")
    st.caption("Ground truth = dokumen (dan halaman) yang benar-benar memuat jawaban. Centang *terverifikasi* hanya setelah memeriksa PDF secara manual.")
    docs = [d.filename for d in svc.documents.list_documents() if d.status == "indexed"]
    with st.form("add_q", clear_on_submit=True):
        q = st.text_input("Pertanyaan")
        picked = st.multiselect("Dokumen ground truth", docs)
        pages_txt = st.text_input("Halaman relevan (opsional, pisahkan koma)", placeholder="mis. 3,4 — kosong = tingkat dokumen")
        verified = st.checkbox("Ground truth sudah saya verifikasi manual")
        if st.form_submit_button("Tambah pertanyaan", type="primary"):
            try:
                pages = [int(x) for x in pages_txt.replace(" ", "").split(",") if x]
            except ValueError:
                pages = None
            if not q.strip() or not picked:
                st.error("Isi pertanyaan dan pilih minimal satu dokumen.")
            elif pages is None:
                st.error("Format halaman tidak valid.")
            else:
                svc.dataset.add(q, [{"document": d, "pages": pages} for d in picked], verified)
                st.rerun()
    for it in items:
        with st.expander(f"#{it.id} {'✅' if it.verified else '⏳'} {it.question}"):
            st.json(it.ground_truth)
            c1, c2 = st.columns(2)
            if c1.button("Tandai terverifikasi" if not it.verified else "Batalkan verifikasi", key=f"v{it.id}"):
                all_items = svc.dataset.load()
                for x in all_items:
                    if x.id == it.id:
                        x.verified = not x.verified
                svc.dataset.save(all_items)
                st.rerun()
            if c2.button("Hapus", key=f"d{it.id}"):
                svc.dataset.delete(it.id)
                st.rerun()

with tab_run:
    usable = svc.dataset.usable()
    st.write(f"Pertanyaan terverifikasi yang akan dievaluasi: **{len(usable)}**")
    ks = st.multiselect("Nilai K", [1, 3, 5, 10], default=[1, 3, 5])
    if st.button("Jalankan evaluasi", type="primary", disabled=not usable or not ks or svc.store.count() == 0,
                 icon=":material/play_arrow:"):
        bar = st.progress(0.0, text="Menjalankan…")
        result = run_evaluation(svc.retriever, usable, tuple(sorted(ks)),
                                progress=lambda d, t: bar.progress(d / t, text=f"{d}/{t} pengujian"))
        path = save_result(result, config.RESULTS_DIR)
        st.session_state["last_eval"] = result
        bar.empty()
        st.success(f"Selesai. Hasil disimpan: {path.name}")
    if "last_eval" in st.session_state:
        show_result(st.session_state["last_eval"], "run")
    else:
        empty_state("Belum ada hasil", "Tambahkan dan verifikasi pertanyaan di tab Dataset, lalu jalankan evaluasi. "
                    "Angka hanya muncul dari pengujian yang benar-benar dijalankan.", "📈")

with tab_saved:
    files = list_results(config.RESULTS_DIR)
    if not files:
        empty_state("Belum ada hasil tersimpan", "Hasil tiap evaluasi otomatis tersimpan di data/evaluation/results.", "🗃️")
    else:
        pick = st.selectbox("Pilih hasil", files, format_func=lambda p: p.name)
        data = json.loads(pick.read_text(encoding="utf-8"))
        show_result(data, "saved")
        st.download_button("Unduh JSON", pick.read_bytes(), pick.name, "application/json", icon=":material/download:")
