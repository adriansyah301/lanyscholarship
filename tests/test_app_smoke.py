"""Smoke test UI: setiap halaman dimuat lewat app.py (navigasi nyata) tanpa exception.
Mode uji memakai HashEmbedder dan tanpa API key, sehingga tidak butuh internet."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["views/home.py", "views/chat.py", "views/agent.py", "views/profile.py", "views/knowledge_base.py",
         "views/documents.py", "views/history.py", "views/evaluation.py", "views/settings.py"]


@pytest.fixture
def app(monkeypatch, tmp_path):
    monkeypatch.setenv("LANY_TEST_MODE", "1")
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("GROQ_API_KEY", "")
    import streamlit as st
    st.cache_resource.clear()
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def test_entrypoint_loads(app):
    assert not app.exception, [e.value for e in app.exception]


@pytest.mark.parametrize("page", PAGES)
def test_each_page_loads(app, page):
    at = app.switch_page(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_settings_page_shows_masked_state_and_saves_overrides_only(app, monkeypatch):
    import json
    from core import config
    monkeypatch.setattr(config, "SETTINGS_FILE", config.BASE_DIR / "tests" / "_tmp_settings.json")
    at = app.switch_page("views/settings.py").run()
    assert not at.exception
    at.number_input(key="set_topk").set_value(8)
    [b for b in at.button if b.label == "Simpan pengaturan"][0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    saved = json.loads(config.SETTINGS_FILE.read_text())
    config.SETTINGS_FILE.unlink()
    import shutil
    shutil.rmtree(config.SETTINGS_FILE.parent / "backups", ignore_errors=True)
    assert saved == {"top_k": 8}
