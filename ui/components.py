"""Komponen UI reusable LANY. Semua teks dinamis di-escape sebelum masuk HTML."""
from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

from core import config
from core.types import BELUM_DIKETAHUI, SESUAI, TIDAK_SESUAI
from services.container import Services, build_services
from ui.theme import inject_theme

esc = html.escape


def _h(s: str) -> str:
    """Hilangkan indentasi/baris kosong agar markdown tidak menganggap HTML sebagai code block."""
    return "".join(line.strip() for line in s.strip().splitlines())


def html_block(s: str) -> None:
    st.markdown(_h(s), unsafe_allow_html=True)


# ------------------------------------------------------------------ services
@st.cache_resource(show_spinner="Menyiapkan sistem LANY…")
def get_services() -> Services:
    config.setup_logging()
    config.ensure_directories()
    return build_services()


def refresh_services() -> None:
    st.cache_resource.clear()


def inject_css() -> None:
    inject_theme()


# ------------------------------------------------------------------ status AI (nyata)
def set_connection_result(res) -> None:
    st.session_state["llm_conn"] = {"status": res.status, "label": res.label, "model": res.model,
                                    "detail": res.detail, "time": datetime.now().strftime("%H:%M:%S")}


def ai_status(svc: Services) -> tuple[str, str, str]:
    """(label, warna, detail). CONNECTED hanya jika tes koneksi nyata pada model aktif berhasil."""
    if not config.get_api_key():
        return "API KEY BELUM DIATUR", "red", "Isi GROQ_API_KEY di file .env"
    c = st.session_state.get("llm_conn")
    if c and c["model"] == svc.settings.llm_model:
        color = "green" if c["status"] == "CONNECTED" else "red"
        return c["label"], color, f"{c['model']} · diuji {c['time']}"
    return "BELUM DIUJI", "amber", f"{svc.settings.llm_model} · jalankan Test Connection di Pengaturan"


def llm_ready() -> bool:
    return config.get_api_key() is not None


# ------------------------------------------------------------------ elemen dasar
def badge(label: str, color: str = "gray", icon: str = "") -> str:
    cls = {"green": "b-green", "red": "b-red", "amber": "b-amber", "blue": "b-blue", "violet": "b-violet"}.get(color, "b-gray")
    return f'<span class="lany-badge {cls}">{esc(icon + " " if icon else "")}{esc(label)}</span>'


STATUS_STYLE = {SESUAI: ("green", "✓"), TIDAK_SESUAI: ("red", "✕"), BELUM_DIKETAHUI: ("amber", "?")}
DOC_STATUS = {"pending": ("PENDING", "gray"), "processing": ("PROCESSING", "blue"),
              "indexed": ("INDEXED", "green"), "failed": ("FAILED", "red")}


def status_badge(status: str) -> str:
    color, icon = STATUS_STYLE.get(status, ("gray", ""))
    return badge(status.upper(), color, icon)


def page_header(title: str, subtitle: str = "", icon: str = "✨") -> None:
    html_block(f'<div class="lany-pagehead"><div class="lany-icon">{esc(icon)}</div>'
               f'<div><h2>{esc(title)}</h2><p>{esc(subtitle)}</p></div></div>')


gradient_header = page_header


def section_header(text: str) -> None:
    html_block(f'<div class="lany-section">{esc(text)}</div>')


def metric_card(label: str, value, hint: str = "", accent: str = "#5146E5") -> None:
    h = f'<div class="h">{esc(hint)}</div>' if hint else ""
    html_block(f'<div class="lany-metric" style="--accent:{accent}"><div class="v">{esc(str(value))}</div>'
               f'<div class="l">{esc(label)}</div>{h}</div>')


def modern_card(title: str, body: str, icon: str = "", hover: bool = True) -> None:
    ic = f'<div class="lany-icon">{esc(icon)}</div>' if icon else ""
    html_block(f'<div class="lany-card {"hover" if hover else ""}">{ic}<h4>{esc(title)}</h4><p>{esc(body)}</p></div>')


def empty_state(title: str, body: str, icon: str = "📭") -> None:
    html_block(f'<div class="lany-empty"><div class="e">{esc(icon)}</div><h4>{esc(title)}</h4><p>{esc(body)}</p></div>')


def loading_state(text: str = "Memproses…") -> None:
    html_block(f'<div class="lany-loading"><i></i><i></i><i></i><span>{esc(text)}</span></div>')


def connection_status(svc: Services) -> None:
    label, color, detail = ai_status(svc)
    html_block(f'<div class="lany-card" style="padding:.7rem 1rem">{badge(label, color)}'
               f'<span style="margin-left:.6rem;color:var(--muted);font-size:.85rem">{esc(detail)}</span></div>')


def hero(greeting: str, title_html: str, subtitle: str) -> None:
    """title_html: HTML tepercaya (bukan input pengguna)."""
    html_block(f'''<div class="lany-hero">
<svg class="net" viewBox="0 0 360 260" fill="none" xmlns="http://www.w3.org/2000/svg"><g stroke="#A78BFA" stroke-opacity=".6" stroke-width="1.2">
<path d="M40 60L130 30L220 90L320 50M130 30L110 140L220 90M110 140L230 190L320 120M220 90L230 190M40 60L110 140M320 50L320 120"/></g>
<g fill="#22D3EE"><circle cx="40" cy="60" r="5"/><circle cx="130" cy="30" r="6"/><circle cx="220" cy="90" r="7"/><circle cx="320" cy="50" r="5"/>
<circle cx="110" cy="140" r="6"/><circle cx="230" cy="190" r="6"/><circle cx="320" cy="120" r="5"/></g></svg>
<div class="orb" style="width:120px;height:120px;right:18%;bottom:-40px;background:radial-gradient(circle,rgba(34,211,238,.5),transparent 70%)"></div>
<div class="orb" style="width:90px;height:90px;left:42%;top:-30px;background:radial-gradient(circle,rgba(167,139,250,.55),transparent 70%);animation-delay:1.5s"></div>
<span class="eyebrow">{esc(greeting)}</span><h1>{title_html}</h1><p>{esc(subtitle)}</p></div>''')


def greeting(name: str = "") -> str:
    h = datetime.now().hour
    part = "Selamat pagi" if h < 11 else "Selamat siang" if h < 15 else "Selamat sore" if h < 19 else "Selamat malam"
    return f"👋 {part}{', ' + name if name else ''}"


# ------------------------------------------------------------------ KB / AI guard
def require_kb(svc: Services) -> bool:
    if svc.store.count() == 0:
        empty_state("Knowledge Base masih kosong", "Unggah dan index dokumen PDF beasiswa resmi untuk mulai.", "📚")
        st.page_link("views/documents.py", label="Buka Manajemen Dokumen", icon=":material/upload_file:")
        return False
    return True


def llm_notice(svc: Services | None = None) -> None:
    if not llm_ready():
        st.info("GROQ_API_KEY belum diatur di `.env`. LANY tetap menampilkan hasil retrieval dan rule-based, "
                "tanpa penjelasan LLM.", icon=":material/info:")


# ------------------------------------------------------------------ sumber & dokumen
def source_card(i: int, s: dict, cited: bool = False) -> None:
    year = f" · {s['year']}" if s.get("year") else ""
    mark = badge("DIRUJUK", "green") if cited else ""
    html_block(f'<div class="lany-src"><div class="t">[S{i}] {esc(str(s.get("filename", "")))} {mark}</div>'
               f'<div class="s">Halaman {esc(str(s.get("page", "-")))} · {esc(str(s.get("scholarship_name", "")))}{esc(year)}'
               f' · {esc(str(s.get("category", "")))}</div></div>')


def render_sources(sources: list[dict], cited: list[int] | None = None) -> None:
    if not sources:
        return
    cited_set = set(cited or [])
    with st.expander(f"Sumber referensi ({len(sources)})", icon=":material/menu_book:"):
        for i, s in enumerate(sources, start=1):
            source_card(i, s, i in cited_set)
            txt = s.get("text", "")
            st.caption(txt[:700] + ("…" if len(txt) > 700 else ""))


def document_card(d, size_label: str) -> None:
    label, color = DOC_STATUS.get(d.status, (d.status.upper(), "gray"))
    year = d.year or "-"
    html_block(f'''<div class="lany-card hover" style="padding:.9rem 1.1rem">
<div style="display:flex;justify-content:space-between;gap:.6rem;flex-wrap:wrap"><b>📄 {esc(d.filename)}</b>{badge(label, color)}</div>
<div style="margin-top:.4rem"><span class="lany-chip">{esc(d.scholarship_name)}</span><span class="lany-chip">{esc(d.category)}</span>
<span class="lany-chip">Tahun {esc(str(year))}</span><span class="lany-chip">{esc(size_label)}</span>
<span class="lany-chip">{d.pages} hlm</span><span class="lany-chip">{d.chunks} chunk</span></div></div>''')


def human_size(n: int) -> str:
    return f"{n / 1024:.0f} KB" if n < 1024 * 1024 else f"{n / 1024 / 1024:.1f} MB"


# ------------------------------------------------------------------ hasil agent
def render_program(p, index: int) -> None:
    c = p.counts
    cats = "".join(f'<span class="lany-chip">{esc(x)}</span>' for x in p.categories)
    yrs = "".join(f'<span class="lany-chip">{y}</span>' for y in p.years)
    html_block(f'''<div class="lany-program-head"><div class="rank">#{index}</div><div style="flex:1">
<div style="font-size:1.15rem;font-weight:800">{esc(p.name)}</div><div style="opacity:.92;font-size:.88rem">{esc(p.label)}</div></div></div>''')
    html_block(f'{cats}{yrs}')
    m1, m2, m3 = st.columns(3)
    with m1:
        metric_card("Sesuai", c[SESUAI], accent="#22C55E")
    with m2:
        metric_card("Tidak sesuai", c[TIDAK_SESUAI], accent="#EF4444")
    with m3:
        metric_card("Belum diketahui", c[BELUM_DIKETAHUI], accent="#F59E0B")
    section_header("Kriteria & bukti dokumen")
    for cr in p.criteria:
        cls = {SESUAI: "ok", TIDAK_SESUAI: "no"}.get(cr.status, "unk")
        evid = "".join(f'<div class="lany-src"><div class="t">{esc(e.filename)} · hlm. {e.page}</div>'
                       f'<div class="s"><i>{esc(e.snippet)}</i></div></div>' for e in cr.evidence)
        html_block(f'<div class="lany-crit {cls}"><div style="display:flex;justify-content:space-between;gap:.5rem;flex-wrap:wrap">'
                   f'<span class="n">{esc(cr.name)}</span>{status_badge(cr.status)}</div>'
                   f'<div class="r"><b>Menurut dokumen:</b> {esc(cr.requirement)}</div>'
                   f'<div class="r"><b>Analisis:</b> {esc(cr.reason)}</div>{evid}</div>')
    if p.undetected:
        st.caption("Tidak terdeteksi pada cuplikan dokumen: " + ", ".join(p.undetected) + ". Periksa dokumen resmi.")
    section_header("Checklist persiapan")
    for j, item in enumerate(p.checklist):
        icon = {"dokumen": "📄", "periksa": "🔎", "peringatan": "⚠️"}.get(item["type"], "•")
        src = f" _({item['source']})_" if item["source"] else ""
        st.checkbox(f"{icon} {item['text']}{src}", key=f"chk_{index}_{j}_{p.name}")
    if p.sources:
        with st.expander("Referensi dokumen yang dianalisis", icon=":material/menu_book:"):
            for s in p.sources:
                st.markdown(f"- {s['filename']} · hlm. {s['page']}")


# ------------------------------------------------------------------ sidebar
def sidebar_status(svc: Services) -> None:
    stats = svc.documents.stats()
    kb_label, kb_color = ("TERISI", "green") if stats["chunks"] else ("KOSONG", "amber")
    ai_label, ai_color, ai_detail = ai_status(svc)
    html_block(f'''<div class="lany-side-card"><small>KNOWLEDGE BASE</small><br>{badge(kb_label, kb_color)}
<div style="margin-top:.3rem"><b>{stats["indexed"]}</b> dokumen · <b>{stats["chunks"]}</b> chunk</div></div>
<div class="lany-side-card"><small>KONEKSI AI (GROQ)</small><br>{badge(ai_label, ai_color)}
<div style="margin-top:.3rem"><small>{esc(ai_detail)}</small></div></div>''')
