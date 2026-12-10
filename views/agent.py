import re

import streamlit as st

from core.types import BELUM_DIKETAHUI, SESUAI, TIDAK_SESUAI
from services.profile import completeness
from ui.components import (badge, empty_state, esc, get_services, html_block, llm_notice, metric_card, page_header,
                           render_program, require_kb, section_header)

svc = get_services()
page_header("Scholarship Agent", "Menemukan program dari dokumen, mencocokkan persyaratan dengan profil (rule-based), lalu menjelaskan hasilnya.", "🎯")

profile = svc.profiles.load()
section_header("Ringkasan profil")
chips = [("Jenjang", profile.jenjang), ("Status", profile.status_pendidikan), ("Bidang", profile.bidang_studi),
         ("IPK", f"{profile.ipk:.2f}" if profile.ipk is not None else ""), ("Semester", profile.semester or ""),
         ("Usia", profile.usia or ""), ("Ekonomi", profile.kondisi_ekonomi), ("Prestasi", "ada" if profile.prestasi.strip() else "")]
chip_html = "".join(f'<span class="lany-chip"><b>{esc(k)}:</b> {esc(str(v))}</span>' for k, v in chips if v not in ("", None))
pc = completeness(profile)
html_block(f'<div class="lany-card">{chip_html or "<i>Profil masih kosong</i>"}'
           f'<div style="margin-top:.6rem;font-size:.8rem;color:var(--muted)">Kelengkapan profil: {pc:.0%}</div>'
           f'<div class="lany-progress"><div style="width:{pc:.0%}"></div></div></div>')
st.page_link("views/profile.py", label="Ubah profil", icon=":material/edit:")
if profile.is_empty():
    st.warning("Profil masih kosong, sehingga sebagian besar kriteria akan berstatus *Belum diketahui*.")

llm_notice()
if not require_kb(svc):
    st.stop()

section_header("Tujuan pencarian")
goal = st.text_area("Apa yang Anda cari?", height=90, label_visibility="collapsed",
                    placeholder="Contoh: beasiswa S1 untuk mahasiswa dari keluarga kurang mampu di bidang teknik")
max_programs = st.slider("Jumlah program yang dianalisis", 1, 5, 3)

if st.button("Analisis Beasiswa", type="primary", icon=":material/psychology:"):
    bar = st.progress(0.0, text="Memulai…")
    try:
        st.session_state["agent_result"] = svc.agent.run(profile, goal, max_programs,
                                                         progress=lambda msg, f: bar.progress(min(f, 1.0), text=msg))
    except Exception as exc:  # noqa: BLE001
        st.error(f"Analisis gagal: {exc}")
    bar.empty()

result = st.session_state.get("agent_result")
if not result:
    empty_state("Belum ada analisis", "Tulis tujuan pencarian lalu klik Analisis Beasiswa.", "🧭")
    st.stop()

if result.notice:
    (st.warning if result.error_code or not result.used_llm else st.info)(result.notice, icon=":material/info:")
if not result.programs:
    st.stop()

tot = {SESUAI: 0, TIDAK_SESUAI: 0, BELUM_DIKETAHUI: 0}
for p in result.programs:
    for k, v in p.counts.items():
        tot[k] += v
s1, s2, s3, s4 = st.columns(4)
with s1:
    metric_card("Program dianalisis", len(result.programs), accent="#5146E5")
with s2:
    metric_card("Kriteria sesuai", tot[SESUAI], accent="#22C55E")
with s3:
    metric_card("Tidak sesuai", tot[TIDAK_SESUAI], accent="#EF4444")
with s4:
    metric_card("Belum diketahui", tot[BELUM_DIKETAHUI], accent="#F59E0B")

section_header("Penjelasan")
st.caption("Status kriteria dihitung oleh aturan (rule-based). " + ("Narasi disusun oleh LLM." if result.used_llm else "Narasi dibuat otomatis (tanpa LLM)."))
with st.container(border=True):
    st.markdown(re.sub(r"^#{1,3} ", "#### ", result.narrative, flags=re.M))

section_header("Kandidat beasiswa")
for i, p in enumerate(result.programs, start=1):
    render_program(p, i)
    st.write("")

lines = ["# Hasil Analisis LANY", f"Tujuan: {result.goal}", "", result.narrative, ""]
for p in result.programs:
    c = p.counts
    lines += [f"## {p.name} — {p.label}",
              f"Sesuai: {c[SESUAI]} · Tidak sesuai: {c[TIDAK_SESUAI]} · Belum diketahui: {c[BELUM_DIKETAHUI]}"]
    lines += [f"- **{cr.name}** ({cr.status}): {cr.reason}" for cr in p.criteria]
    lines += ["", "Checklist:"] + [f"- [ ] {i['text']}" for i in p.checklist] + [""]
st.download_button("Unduh hasil (Markdown)", "\n".join(lines), "hasil_analisis_lany.md", "text/markdown", icon=":material/download:")
