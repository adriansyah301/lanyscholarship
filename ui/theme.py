"""Sistem desain terpusat: variabel warna (light/dark), background, komponen, dan animasi ringan.
Semua CSS lokal; tidak ada font/gambar eksternal."""
from __future__ import annotations

import streamlit as st

PALETTE = {
    "navy": "#10172A", "indigo": "#5146E5", "blue": "#3B82F6", "cyan": "#22D3EE",
    "violet": "#A78BFA", "purple": "#8B5CF6", "success": "#22C55E", "warning": "#F59E0B", "danger": "#EF4444",
}
GRADIENT = "linear-gradient(135deg, #5146E5, #3B82F6, #22D3EE)"
CHART_COLORS = ["#5146E5", "#22D3EE", "#A78BFA", "#F59E0B"]

LIGHT = """
--bg: #EEF0FB; --bg2: #E4E9FA; --surface: rgba(255,255,255,.82); --surface-solid: #FFFFFF;
--border: rgba(81,70,229,.14); --text: #10172A; --muted: #5B6478; --shadow: 0 8px 28px rgba(16,23,42,.08);
--glow1: rgba(81,70,229,.20); --glow2: rgba(34,211,238,.18); --glow3: rgba(167,139,250,.20);
--grid: rgba(81,70,229,.06); --chip: rgba(81,70,229,.08); --user-bubble: linear-gradient(135deg,#5146E5,#3B82F6); --ai-bubble: rgba(255,255,255,.88);
"""
DARK = """
--bg: #0B1022; --bg2: #10172A; --surface: rgba(24,32,58,.72); --surface-solid: #151D38;
--border: rgba(167,139,250,.20); --text: #E8ECFA; --muted: #9AA4C2; --shadow: 0 10px 34px rgba(0,0,0,.45);
--glow1: rgba(81,70,229,.35); --glow2: rgba(34,211,238,.16); --glow3: rgba(139,92,246,.28);
--grid: rgba(167,139,250,.07); --chip: rgba(167,139,250,.14); --user-bubble: linear-gradient(135deg,#5146E5,#3B82F6); --ai-bubble: rgba(24,32,58,.85);
"""

BASE_CSS = """
:root { --indigo:#5146E5; --blue:#3B82F6; --cyan:#22D3EE; --violet:#A78BFA; --purple:#8B5CF6;
        --success:#22C55E; --warning:#F59E0B; --danger:#EF4444; --grad: linear-gradient(135deg,#5146E5,#3B82F6,#22D3EE); }
.stApp {
  background:
    radial-gradient(900px 500px at 8% -5%, var(--glow1), transparent 60%),
    radial-gradient(700px 480px at 95% 8%, var(--glow2), transparent 60%),
    radial-gradient(800px 600px at 70% 105%, var(--glow3), transparent 60%),
    linear-gradient(var(--grid) 1px, transparent 1px) 0 0 / 38px 38px,
    linear-gradient(90deg, var(--grid) 1px, transparent 1px) 0 0 / 38px 38px,
    linear-gradient(160deg, var(--bg) 0%, var(--bg2) 100%);
  background-attachment: fixed; color: var(--text);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
.stTextArea textarea, .stTextInput input, .stNumberInput input { background: var(--surface-solid) !important; color: var(--text) !important; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px; }
h1,h2,h3,h4,h5,p,label,span,li,div { color: inherit; }
@keyframes lanyFade { from {opacity:0; transform: translateY(8px);} to {opacity:1; transform:none;} }
@keyframes lanyDots { 0%,80%,100% {transform: scale(.55); opacity:.4;} 40% {transform: scale(1); opacity:1;} }
@keyframes lanyFloat { 0%,100% {transform: translateY(0);} 50% {transform: translateY(-8px);} }
.block-container > div { animation: lanyFade .35s ease both; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] { background: linear-gradient(185deg, #10172A 0%, #1B1F4B 55%, #2A2370 100%); border-right: 1px solid rgba(167,139,250,.18); }
[data-testid="stSidebar"] * { color: #E8ECFA; }
[data-testid="stSidebarNavLink"] { border-radius: 12px; margin: 2px 6px; transition: all .18s ease; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(167,139,250,.18); transform: translateX(3px); }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: linear-gradient(135deg, rgba(81,70,229,.85), rgba(59,130,246,.75)); box-shadow: 0 6px 18px rgba(59,130,246,.35); }
[data-testid="stSidebarNavSeparator"] span, [data-testid="stSidebarNav"] span[class*="Header"] { color: #9AA4C2 !important; letter-spacing:.08em; text-transform: uppercase; font-size:.7rem; }
.lany-side-card { background: rgba(255,255,255,.06); border:1px solid rgba(167,139,250,.22); border-radius:14px; padding:.7rem .85rem; margin:.5rem .3rem; font-size:.82rem; }
.lany-side-card b { color:#fff; } .lany-side-card small { color:#9AA4C2; }

/* ---------- komponen ---------- */
.lany-card { background: var(--surface); border:1px solid var(--border); border-radius:18px; padding:1.1rem 1.3rem; box-shadow: var(--shadow);
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); transition: transform .2s ease, box-shadow .2s ease; margin-bottom:.8rem; }
.lany-card.hover:hover { transform: translateY(-4px); box-shadow: 0 16px 38px rgba(81,70,229,.22); }
.lany-card h4 { margin:.1rem 0 .3rem 0; font-size:1.05rem; } .lany-card p { margin:0; color: var(--muted); font-size:.9rem; }
.lany-icon { width:42px; height:42px; border-radius:12px; display:inline-flex; align-items:center; justify-content:center; font-size:1.3rem; background: var(--grad); color:#fff; margin-bottom:.5rem; box-shadow:0 6px 16px rgba(59,130,246,.35); }
.lany-hero { position:relative; overflow:hidden; background: linear-gradient(135deg,#10172A 0%,#2A2370 45%,#3B82F6 100%); border-radius:24px; padding:2.2rem 2.2rem 2rem 2.2rem;
  color:#fff; box-shadow: 0 18px 50px rgba(81,70,229,.35); margin-bottom:1.2rem; border:1px solid rgba(255,255,255,.12); }
.lany-hero * { color:#fff; }
.lany-hero .eyebrow { display:inline-block; padding:.25rem .7rem; border-radius:999px; background:rgba(255,255,255,.14); font-size:.78rem; letter-spacing:.04em; margin-bottom:.7rem; }
.lany-hero h1 { font-size: 2.35rem; line-height:1.15; margin:.1rem 0 .6rem 0; font-weight:800; max-width: 680px; }
.lany-hero h1 span { background: linear-gradient(90deg,#22D3EE,#A78BFA); -webkit-background-clip:text; background-clip:text; color:transparent; }
.lany-hero p { max-width: 620px; opacity:.9; font-size:1.02rem; margin:0; }
.lany-hero .orb { position:absolute; border-radius:50%; filter: blur(2px); animation: lanyFloat 7s ease-in-out infinite; pointer-events:none; }
.lany-hero svg.net { position:absolute; right:-10px; top:-10px; width:360px; opacity:.55; pointer-events:none; }
.lany-pagehead { display:flex; align-items:center; gap:.9rem; margin-bottom:1.1rem; }
.lany-pagehead .lany-icon { margin:0; }
.lany-pagehead h2 { margin:0; font-size:1.65rem; font-weight:800; } .lany-pagehead p { margin:0; color:var(--muted); font-size:.95rem; }
.lany-section { display:flex; align-items:center; gap:.55rem; margin:1.3rem 0 .6rem 0; font-weight:700; font-size:1.08rem; }
.lany-section:before { content:""; width:5px; height:20px; border-radius:4px; background: var(--grad); }
.lany-metric { background: var(--surface); border:1px solid var(--border); border-radius:16px; padding:.9rem 1.1rem; box-shadow: var(--shadow); position:relative; overflow:hidden; transition: transform .2s ease; }
.lany-metric:hover { transform: translateY(-3px); }
.lany-metric:before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background: var(--accent, var(--indigo)); }
.lany-metric .v { font-size:1.75rem; font-weight:800; line-height:1.1; } .lany-metric .l { color:var(--muted); font-size:.82rem; margin-top:.15rem; }
.lany-metric .h { color:var(--muted); font-size:.74rem; margin-top:.2rem; }
.lany-badge { display:inline-flex; align-items:center; gap:.3rem; padding:.18rem .65rem; border-radius:999px; font-size:.74rem; font-weight:700; letter-spacing:.03em; border:1px solid transparent; white-space:nowrap; }
.b-green { background:rgba(34,197,94,.14); color:#16A34A; border-color:rgba(34,197,94,.35); }
.b-red { background:rgba(239,68,68,.13); color:#DC2626; border-color:rgba(239,68,68,.35); }
.b-amber { background:rgba(245,158,11,.15); color:#B45309; border-color:rgba(245,158,11,.4); }
.b-blue { background:rgba(59,130,246,.14); color:#2563EB; border-color:rgba(59,130,246,.35); }
.b-violet { background:rgba(139,92,246,.15); color:#7C3AED; border-color:rgba(139,92,246,.35); }
.b-gray { background:rgba(100,116,139,.15); color:var(--muted); border-color:rgba(100,116,139,.3); }
.lany-chip { display:inline-block; padding:.15rem .6rem; border-radius:999px; background: var(--chip); font-size:.78rem; margin:.1rem .25rem .1rem 0; }
.lany-src { border-left:3px solid var(--indigo); background: var(--chip); border-radius:0 12px 12px 0; padding:.45rem .8rem; margin:.35rem 0; font-size:.86rem; }
.lany-src .t { font-weight:700; } .lany-src .s { color:var(--muted); font-size:.8rem; }
.lany-empty { text-align:center; padding:2.4rem 1rem; border:1.5px dashed var(--border); border-radius:20px; background: var(--surface); }
.lany-empty .e { font-size:2.4rem; } .lany-empty h4 { margin:.4rem 0 .2rem 0; } .lany-empty p { color:var(--muted); margin:0; }
.lany-loading { display:flex; align-items:center; gap:.5rem; color:var(--muted); font-size:.9rem; padding:.2rem 0; }
.lany-loading i { width:9px; height:9px; border-radius:50%; background: var(--grad); display:inline-block; animation: lanyDots 1.2s infinite ease-in-out; }
.lany-loading i:nth-child(2){animation-delay:.15s} .lany-loading i:nth-child(3){animation-delay:.3s}
.lany-program-head { background: var(--grad); color:#fff; border-radius:16px; padding:.9rem 1.2rem; display:flex; align-items:center; gap:.9rem; margin-bottom:.7rem; }
.lany-program-head * { color:#fff; } .lany-program-head .rank { font-size:1.5rem; font-weight:800; opacity:.9; }
.lany-crit { border:1px solid var(--border); border-radius:14px; padding:.7rem .95rem; margin:.45rem 0; background: var(--surface); }
.lany-crit.ok { border-left:5px solid var(--success); } .lany-crit.no { border-left:5px solid var(--danger); } .lany-crit.unk { border-left:5px solid var(--warning); }
.lany-crit .n { font-weight:700; } .lany-crit .r { color:var(--muted); font-size:.88rem; margin:.15rem 0; }
.lany-progress { height:8px; border-radius:6px; background: var(--chip); overflow:hidden; } .lany-progress > div { height:100%; background: var(--grad); }

/* ---------- widget Streamlit ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a, .stFormSubmitButton > button { border-radius:12px; transition: all .18s ease; font-weight:600; }
.stButton > button:disabled, .stFormSubmitButton > button:disabled { opacity:.45; filter: grayscale(.5); cursor:not-allowed; transform:none !important; box-shadow:none !important; }
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(81,70,229,.28); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] { background: var(--grad); border:0; color:#fff; }
[data-testid="stPageLink"] a, [data-testid="stPageLink"] a * { color: var(--text); }
[data-testid="stPageLink"] a { background: var(--chip); padding:.45rem .9rem; border:1px solid var(--border); }
[data-testid="stPageLink"] a:hover { background: var(--grad); color:#fff; transform: translateY(-2px); }
[data-testid="stPageLink"] a:hover, [data-testid="stPageLink"] a:hover * { color:#fff; }
.stTextInput input, .stTextArea textarea, .stNumberInput input, [data-baseweb="select"] > div { border-radius:12px !important; }
[data-testid="stExpander"] { border:1px solid var(--border); border-radius:14px; background: var(--surface); }
[data-testid="stChatMessage"] { border-radius:18px; border:1px solid var(--border); background: var(--ai-bubble); padding:.8rem 1rem; box-shadow: var(--shadow); animation: lanyFade .3s ease both; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--user-bubble); border:0; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * { color:#fff !important; }
[data-testid="stChatInput"] { border-radius:18px; box-shadow: 0 8px 28px rgba(81,70,229,.18); }
[data-testid="stTabs"] [role="tab"] { border-radius:10px 10px 0 0; font-weight:600; }
[data-testid="stDataFrame"] { border-radius:14px; overflow:hidden; border:1px solid var(--border); }

/* ---------- responsif ---------- */
@media (max-width: 900px) {
  .block-container { padding: 1rem .8rem 3rem .8rem; }
  .lany-hero { padding:1.4rem 1.2rem; border-radius:18px; } .lany-hero h1 { font-size:1.65rem; } .lany-hero svg.net { width:220px; opacity:.35; }
  .lany-metric .v { font-size:1.35rem; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
"""


def current_mode() -> str:
    try:
        t = st.context.theme.type
        return t if t in ("light", "dark") else "light"
    except Exception:  # noqa: BLE001
        return "light"


def inject_theme() -> None:
    mode_vars = DARK if current_mode() == "dark" else LIGHT
    st.markdown(f"<style>:root {{{mode_vars}}}\n{BASE_CSS}</style>", unsafe_allow_html=True)
