import streamlit as st

from ui.components import (badge, empty_state, get_services, html_block, llm_notice, loading_state, page_header,
                           render_sources, require_kb)

svc = get_services()
page_header("Chat AI Beasiswa", "Tanyakan apa saja tentang beasiswa. Jawaban dibangun dari dokumen di Knowledge Base.", "💬")

st.session_state.setdefault("chat_sid", None)
st.session_state.setdefault("chat_messages", [])

SUGGESTIONS = [
    "Beasiswa apa yang tersedia untuk mahasiswa S1?",
    "Apa persyaratan IPK beasiswa ini?",
    "Beasiswa yang tidak mensyaratkan kondisi ekonomi tertentu?",
    "Dokumen apa yang harus disiapkan?",
    "Bandingkan dua beasiswa berdasarkan persyaratan.",
]
METHODS = {"Hybrid (semantic + keyword, RRF)": "hybrid", "Semantic": "semantic", "Keyword (BM25)": "keyword"}

c1, c2, c3 = st.columns([3, 3, 1.5])
method_label = c1.selectbox("Metode retrieval", list(METHODS), index=0)
scholarship = c2.selectbox("Batasi ke program", ["Semua program"] + svc.documents.scholarship_names())
with c3:
    st.write("")
    if st.button("Chat baru", icon=":material/add:", width="stretch"):
        st.session_state.chat_sid, st.session_state.chat_messages = None, []
        st.rerun()
if st.session_state.chat_messages:
    with st.popover("Hapus percakapan ini", icon=":material/delete:"):
        st.write("Percakapan ini akan dihapus dari layar dan dari Riwayat Chat.")
        if st.button("Ya, hapus", type="primary", key="confirm_clear"):
            if st.session_state.chat_sid:
                svc.history.delete(st.session_state.chat_sid)
            st.session_state.chat_sid, st.session_state.chat_messages = None, []
            st.rerun()

llm_notice()
kb_ok = require_kb(svc)

pending = None
if kb_ok and not st.session_state.chat_messages:
    empty_state("Mulai percakapan", "Pilih salah satu pertanyaan di bawah atau tulis pertanyaan Anda sendiri.", "🎓")
    cols = st.columns(2)
    for i, q in enumerate(SUGGESTIONS):
        if cols[i % 2].button(q, key=f"sg{i}", width="stretch"):
            pending = q


def show_message(m: dict) -> None:
    avatar = "🧑‍🎓" if m["role"] == "user" else "🎓"
    with st.chat_message(m["role"], avatar=avatar):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("notice"):
                st.warning(m["notice"], icon=":material/info:")
            render_sources(m.get("sources", []), m.get("cited"))
            with st.expander("Salin jawaban", icon=":material/content_copy:"):
                st.code(m["content"], language=None, wrap_lines=True)


for m in st.session_state.chat_messages:
    show_message(m)

question = st.chat_input("Tulis pertanyaan tentang beasiswa…", disabled=not kb_ok) if kb_ok else None
question = question or pending
if kb_ok and question:
    if st.session_state.chat_sid is None:
        st.session_state.chat_sid = svc.history.new_session()
    sid = st.session_state.chat_sid
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat_messages]
    st.session_state.chat_messages.append({"role": "user", "content": question})
    svc.history.append(sid, "user", question)
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🎓"):
        slot = st.empty()
        with slot.container():
            loading_state("Mencari di dokumen dan menyusun jawaban…")
        try:
            filters = None if scholarship == "Semua program" else {"scholarship_name": scholarship}
            ans = svc.pipeline.answer(question, method=METHODS[method_label], history=history, filters=filters)
        except Exception as exc:  # noqa: BLE001
            slot.empty()
            st.error(f"Terjadi kesalahan saat memproses pertanyaan: {exc}")
            st.stop()
        slot.empty()
        st.markdown(ans.answer)
        if ans.notice:
            st.warning(ans.notice, icon=":material/info:")
        render_sources(ans.sources, ans.cited)
        with st.expander("Salin jawaban", icon=":material/content_copy:"):
            st.code(ans.answer, language=None, wrap_lines=True)
    st.session_state.chat_messages.append({"role": "assistant", "content": ans.answer, "sources": ans.sources,
                                           "cited": ans.cited, "notice": ans.notice})
    svc.history.append(sid, "assistant", ans.answer, ans.sources,
                       {"method": ans.method, "used_llm": ans.used_llm, "cited": ans.cited, "notice": ans.notice})
