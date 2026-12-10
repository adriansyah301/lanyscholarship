import platform
import sys
from importlib import metadata

import pandas as pd
import streamlit as st

from core import config
from core.config import GROQ_MODELS, PROVIDER, Settings
from rag.llm import GroqLLM, LLMUnavailable, is_reasoning_model
from ui.components import (badge, esc, get_services, html_block, page_header, refresh_services, section_header,
                           set_connection_result)

svc = get_services()
s = svc.settings
sources = config.settings_sources()
page_header("Pengaturan", "Konfigurasi AI, RAG, embedding, dan vector database. API key hanya dibaca dari file .env.", "⚙️")


def src(name: str) -> str:
    return f"Sumber nilai: {sources.get(name, 'default')}"


def ver(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "tidak terpasang"


# ------------------------------------------------ 1. AI Provider
section_header("1 · AI Provider")
with st.container(border=True):
    st.markdown(f"**Provider:** {PROVIDER} · **Model aktif:** `{s.llm_model}`")
    st.caption("Provider lain belum didukung. Model aktif adalah model yang tersimpan; ubah di bagian Model Configuration lalu simpan.")

# ------------------------------------------------ 2. API Connection
section_header("2 · API Connection")
key = config.get_api_key()
with st.container(border=True):
    if key:
        html_block(f'{badge("API KEY TERDETEKSI", "green")} <span class="lany-chip">{esc(config.mask_key(key))}</span>')
    else:
        html_block(badge("API KEY BELUM DIATUR", "red"))
        st.info("Salin `.env.example` menjadi `.env`, isi `GROQ_API_KEY=...`, simpan, lalu restart aplikasi.")
    st.caption("Key tidak pernah ditampilkan lengkap, tidak ditulis ke log, dan tidak dapat diubah dari halaman ini.")

    models = st.session_state.get("groq_models") or []
    options = list(dict.fromkeys([s.llm_model] + models + GROQ_MODELS))
    model = st.selectbox("Model untuk diuji / dipakai", options, index=0, key="set_model",
                         help="Tes koneksi memakai model yang dipilih di sini, sebelum Anda menyimpannya.")
    b1, b2 = st.columns(2)
    live = GroqLLM(Settings(**{**s.__dict__, "llm_model": model}))
    if b1.button("Test Connection", type="primary", icon=":material/wifi:", disabled=not key, width="stretch"):
        with st.spinner("Mengirim permintaan uji ke Groq…"):
            res = live.test_connection(model)
        set_connection_result(res)
        st.session_state["conn_detail"] = res
        st.rerun()
    if b2.button("Muat daftar model dari Groq", icon=":material/download:", disabled=not key, width="stretch"):
        try:
            with st.spinner("Mengambil daftar model…"):
                st.session_state["groq_models"] = live.list_models()
            st.rerun()
        except LLMUnavailable as exc:
            st.error(f"{exc.label}: {exc} {exc.hint}")

    res = st.session_state.get("conn_detail")
    if res:
        color = {"CONNECTED": "green", "RATE_LIMITED": "amber", "TIMEOUT": "amber"}.get(res.status, "red")
        html_block(f'{badge(res.label, color)} <span class="lany-chip">{esc(res.model)}</span>'
                   f'<span class="lany-chip">{res.latency_ms} ms</span>')
        (st.success if res.ok else st.error)(res.detail)
        if res.hint:
            st.info(f"**Solusi:** {res.hint}")
        if res.suggestions:
            st.write("Model yang tersedia untuk key Anda:", ", ".join(f"`{m}`" for m in res.suggestions))

# ------------------------------------------------ 3. Model Configuration
section_header("3 · Model Configuration")
with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    temp = c1.number_input("Temperature", 0.0, 1.0, float(s.temperature), 0.05, key="set_temp", help=src("temperature"))
    max_tok = c2.number_input("Max output tokens", 256, 8192, int(s.max_output_tokens), 128, key="set_maxtok",
                              help="Model reasoning memakai sebagian token untuk berpikir; beri ruang cukup. " + src("max_output_tokens"))
    timeout = c3.number_input("Timeout (detik)", 5, 180, int(s.llm_timeout), 5, key="set_timeout", help=src("llm_timeout"))
    reasoning = "low"
    if is_reasoning_model(model):
        reasoning = st.selectbox("Reasoning effort", ["low", "medium", "high"], index=["low", "medium", "high"].index(s.reasoning_effort)
                                 if s.reasoning_effort in ("low", "medium", "high") else 0, key="set_reason",
                                 help="Hanya untuk model reasoning (mis. gpt-oss). 'low' menghemat token dan mencegah jawaban kosong.")
    else:
        st.caption("Model ini bukan model reasoning; pengaturan reasoning effort tidak dipakai.")

# ------------------------------------------------ 4. RAG Configuration
section_header("4 · RAG Configuration")
with st.container(border=True):
    r1, r2, r3 = st.columns(3)
    top_k = r1.number_input("Top-K", 1, 20, int(s.top_k), key="set_topk", help=src("top_k"))
    pool = r2.number_input("Candidate pool (hybrid)", 5, 100, int(s.candidate_pool), key="set_pool", help=src("candidate_pool"))
    rrf = r3.number_input("RRF k", 1, 200, int(s.rrf_k), key="set_rrf", help=src("rrf_k"))
    r4, r5, r6 = st.columns(3)
    chunk = r4.number_input("Chunk size (karakter)", 200, 3000, int(s.chunk_size), 50, key="set_chunk", help=src("chunk_size"))
    overlap = r5.number_input("Chunk overlap", 0, 1000, int(s.chunk_overlap), 10, key="set_overlap", help=src("chunk_overlap"))
    ctx = r6.number_input("Context limit (karakter)", 1000, 20000, int(s.max_context_chars), 500, key="set_ctx", help=src("max_context_chars"))
    st.caption("Mengubah chunk size/overlap hanya berlaku untuk dokumen yang di-index setelahnya. Gunakan 'Index ulang' agar konsisten.")

# ------------------------------------------------ 5. Embedding
section_header("5 · Embedding")
with st.container(border=True):
    emb = st.text_input("Embedding model (sentence-transformers)", s.embedding_model, key="set_emb",
                        help="Mengganti model mengubah dimensi vektor: index ulang semua dokumen setelah menyimpan. " + src("embedding_model"))
    st.caption(f"Embedder aktif saat ini: `{svc.embedder.name}`")

# ------------------------------------------------ Simpan / reset
save_col, reset_col = st.columns([1, 1])
with save_col:
    if st.button("Simpan pengaturan", type="primary", icon=":material/save:", width="stretch"):
        if overlap >= chunk:
            st.error("Chunk overlap harus lebih kecil dari chunk size.")
        elif not emb.strip():
            st.error("Embedding model tidak boleh kosong.")
        else:
            new = Settings(**{**s.__dict__, "llm_model": model, "embedding_model": emb.strip(), "top_k": int(top_k),
                              "candidate_pool": int(pool), "rrf_k": int(rrf), "chunk_size": int(chunk), "chunk_overlap": int(overlap),
                              "temperature": float(temp), "max_context_chars": int(ctx), "max_output_tokens": int(max_tok),
                              "llm_timeout": int(timeout), "reasoning_effort": reasoning})
            config.save_settings(new)
            refresh_services()
            st.toast("Pengaturan tersimpan (cadangan lama dibuat otomatis)", icon="✅")
            st.success("Pengaturan tersimpan. Model aktif sekarang: " + new.llm_model)
            if new.embedding_model != s.embedding_model:
                st.warning("Model embedding berubah. Index ulang semua dokumen agar pencarian konsisten.")
with reset_col:
    with st.popover("Reset pengaturan ke default", icon=":material/restart_alt:", width="stretch"):
        st.write("Semua override di `data/settings.json` dihapus (dicadangkan dulu). Nilai kembali ke default / `.env`. "
                 "API key, dokumen, ChromaDB, profil, dan riwayat tidak berubah.")
        if st.button("Ya, reset pengaturan", type="primary"):
            bak = config.reset_settings()
            for k in [k for k in st.session_state if str(k).startswith("set_")]:
                del st.session_state[k]
            st.session_state.pop("conn_detail", None)
            st.session_state.pop("llm_conn", None)
            refresh_services()
            st.success(f"Pengaturan direset. Cadangan: {bak.name if bak else '(tidak ada file sebelumnya)'}")
            st.rerun()

# ------------------------------------------------ 6. Vector Database
section_header("6 · Vector Database (ChromaDB)")
with st.container(border=True):
    try:
        n, ok = svc.store.count(), True
    except Exception:  # noqa: BLE001
        n, ok = 0, False
    html_block(f'{badge("ONLINE" if ok else "ERROR", "green" if ok else "red")}'
               f'<span class="lany-chip">{n} chunk</span><span class="lany-chip">{svc.documents.stats()["indexed"]} dokumen ter-index</span>')
    st.text_input("Collection name", s.collection_name, disabled=True, help="Diubah lewat CHROMA_COLLECTION di .env. Mengganti nama = koleksi baru yang kosong.")
    st.text_input("Chroma path", str(s.chroma_path), disabled=True, help="Diubah lewat CHROMA_DIR di .env.")
    v1, v2 = st.columns(2)
    with v1:
        if st.button("Index ulang semua dokumen", icon=":material/refresh:", width="stretch"):
            bar = st.progress(0.0)
            cnt = svc.documents.reindex_all(lambda i, t, name: bar.progress(i / t, text=f"{i}/{t} {name}"))
            bar.empty()
            st.success(f"{cnt} dokumen berhasil di-index ulang (vektor lama diganti hanya setelah embedding baru berhasil).")
    with v2:
        with st.popover("Reset Knowledge Base…", icon=":material/delete_sweep:", width="stretch"):
            st.warning("Menghapus SEMUA vektor di ChromaDB. File PDF tetap ada dan bisa di-index ulang. Tindakan ini tidak dapat dibatalkan.")
            typed = st.text_input("Ketik RESET untuk melanjutkan")
            if st.button("Hapus vektor", disabled=typed != "RESET"):
                svc.documents.reset_knowledge_base()
                st.success("Vektor dihapus. Jalankan 'Index ulang semua dokumen'.")

# ------------------------------------------------ 7. System Information
section_header("7 · System Information")
with st.container(border=True):
    info = pd.DataFrame([
        ("LANY", config.APP_VERSION), ("Python", platform.python_version()), ("Streamlit", ver("streamlit")),
        ("ChromaDB", ver("chromadb")), ("Groq SDK", ver("groq")), ("Sentence-Transformers", ver("sentence-transformers")),
        ("PyMuPDF", ver("pymupdf")), ("File log", str(config.LOGS_DIR / "app.log")),
        ("File pengaturan", str(config.SETTINGS_FILE)),
    ], columns=["Komponen", "Nilai"])
    st.dataframe(info, hide_index=True, width="stretch")
    with st.expander("Sumber nilai pengaturan (default / .env / settings.json)"):
        st.dataframe(pd.DataFrame([(k, str(getattr(s, k)), v) for k, v in sources.items()], columns=["Pengaturan", "Nilai", "Sumber"]),
                     hide_index=True, width="stretch")
