"""LANY — Scholarship Intelligence Platform. Jalankan: python -m streamlit run app.py"""
from pathlib import Path

import streamlit as st

from core import config

ASSETS = Path(__file__).parent / "assets"
st.set_page_config(page_title=f"{config.APP_NAME} — {config.APP_TAGLINE}", page_icon=str(ASSETS / "lany_icon.svg"),
                   layout="wide", initial_sidebar_state="expanded")

from ui.components import get_services, inject_css, sidebar_status  # noqa: E402

inject_css()
st.logo(str(ASSETS / "lany_logo.svg"), icon_image=str(ASSETS / "lany_icon.svg"), size="large")

NAV = {
    "Utama": [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/chat.py", title="Chat AI Beasiswa", icon=":material/forum:"),
        st.Page("views/agent.py", title="Scholarship Agent", icon=":material/psychology:"),
    ],
    "Data": [
        st.Page("views/profile.py", title="Profil Mahasiswa", icon=":material/account_circle:"),
        st.Page("views/knowledge_base.py", title="Knowledge Base", icon=":material/library_books:"),
        st.Page("views/documents.py", title="Manajemen Dokumen", icon=":material/upload_file:"),
    ],
    "Analitik & Sistem": [
        st.Page("views/history.py", title="Riwayat Chat", icon=":material/history:"),
        st.Page("views/evaluation.py", title="Evaluasi RAG", icon=":material/analytics:"),
        st.Page("views/settings.py", title="Pengaturan", icon=":material/settings:"),
    ],
}

page = st.navigation(NAV)
with st.sidebar:
    sidebar_status(get_services())
page.run()
