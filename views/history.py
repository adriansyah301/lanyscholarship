import streamlit as st

from ui.components import empty_state, esc, get_services, html_block, page_header, render_sources

svc = get_services()
page_header("Riwayat Chat", "Percakapan tersimpan di komputer Anda.", "🕘")

q = st.text_input("Cari riwayat", placeholder="cari judul atau isi percakapan…", label_visibility="collapsed")
sessions = svc.history.sessions(q)
if not sessions:
    empty_state("Belum ada riwayat" if not q else "Tidak ada hasil", "Mulai bertanya di Chat AI Beasiswa agar percakapan tersimpan di sini."
                if not q else "Coba kata kunci lain.", "🕘")
    st.stop()

if "hist_open" not in st.session_state or st.session_state.hist_open not in {s["id"] for s in sessions}:
    st.session_state.hist_open = sessions[0]["id"]

left, right = st.columns([2, 3])
with left:
    for s in sessions:
        active = s["id"] == st.session_state.hist_open
        html_block(f'<div class="lany-card hover" style="padding:.7rem .9rem;{"border-color:#5146E5" if active else ""}">'
                   f'<b>{esc(s["title"])}</b><div style="color:var(--muted);font-size:.78rem">{esc(s["updated"])} · {s["n_messages"]} pesan</div>'
                   f'<div style="font-size:.84rem;margin-top:.2rem">{esc(s["preview"])}</div></div>')
        if st.button("Buka", key=f"o{s['id']}", width="stretch", disabled=active):
            st.session_state.hist_open = s["id"]
            st.rerun()

with right:
    sid = st.session_state.hist_open
    sess = svc.history.get(sid)
    b1, b2, b3 = st.columns(3)
    if b1.button("Lanjutkan di Chat", icon=":material/forum:", type="primary"):
        st.session_state.chat_sid = sid
        st.session_state.chat_messages = [{"role": m["role"], "content": m["content"], "sources": m.get("sources", []),
                                           "cited": m.get("meta", {}).get("cited", []), "notice": m.get("meta", {}).get("notice", "")}
                                          for m in sess["messages"]]
        st.switch_page("views/chat.py")
    b2.download_button("Ekspor", svc.history.export_markdown(sid), f"chat_{sid}.md", "text/markdown", icon=":material/download:")
    with b3.popover("Hapus", icon=":material/delete:"):
        st.write("Hapus percakapan ini?")
        if st.button("Ya, hapus", key="hdel", type="primary"):
            svc.history.delete(sid)
            st.rerun()
    for m in sess["messages"]:
        with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🎓"):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                render_sources(m.get("sources", []), m.get("meta", {}).get("cited"))

with st.expander("Zona hati-hati"):
    if st.checkbox("Saya ingin menghapus SELURUH riwayat chat") and st.button("Hapus semua riwayat", type="primary"):
        svc.history.clear()
        st.session_state.chat_sid, st.session_state.chat_messages = None, []
        st.rerun()
