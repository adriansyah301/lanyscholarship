import streamlit as st

from core.types import ECONOMIC_OPTIONS, JENJANG_OPTIONS, STATUS_OPTIONS, StudentProfile
from services.profile import completeness, validate_profile
from ui.components import get_services, html_block, page_header, section_header

svc = get_services()
page_header("Profil Mahasiswa", "Data disimpan lokal di komputer Anda dan dipakai untuk mencocokkan persyaratan. Semua kolom opsional.", "🧑‍🎓")
p = svc.profiles.load()
pc = completeness(p)
html_block(f'<div class="lany-card"><b>Kelengkapan profil: {pc:.0%}</b><div class="lany-progress" style="margin-top:.4rem">'
           f'<div style="width:{pc:.0%}"></div></div></div>')


def idx(options, value):
    return options.index(value) if value in options else 0


with st.form("profile_form"):
    with st.container(border=True):
        section_header("👤 Identitas")
        a, b = st.columns([2, 1])
        nama = a.text_input("Nama panggilan", p.nama, placeholder="untuk sapaan di Home")
        usia = b.number_input("Usia", 15, 60, p.usia, 1, placeholder="opsional")
    with st.container(border=True):
        section_header("🎓 Informasi akademik")
        c1, c2 = st.columns(2)
        jenjang = c1.selectbox("Jenjang pendidikan", JENJANG_OPTIONS, index=idx(JENJANG_OPTIONS, p.jenjang))
        status = c2.selectbox("Status pendidikan", STATUS_OPTIONS, index=idx(STATUS_OPTIONS, p.status_pendidikan))
        bidang = st.text_input("Bidang studi / program studi", p.bidang_studi, placeholder="mis. Teknik Informatika")
        c3, c4 = st.columns(2)
        ipk = c3.number_input("IPK (skala 4,00)", 0.0, 4.0, p.ipk, 0.01, format="%.2f", placeholder="kosongkan bila belum ada")
        semester = c4.number_input("Semester saat ini", 1, 14, p.semester, 1, placeholder="opsional")
    with st.container(border=True):
        section_header("🏆 Prestasi & minat")
        prestasi = st.text_area("Prestasi (akademik / non-akademik)", p.prestasi, height=90)
        minat = st.text_input("Minat studi", p.minat_studi)
    with st.container(border=True):
        section_header("💰 Kondisi ekonomi (hanya bila relevan)")
        ekonomi = st.selectbox("Kondisi ekonomi", ECONOMIC_OPTIONS, index=idx(ECONOMIC_OPTIONS, p.kondisi_ekonomi),
                               help="Dipakai hanya jika persyaratan beasiswa menyebut kriteria ekonomi.")
    with st.container(border=True):
        section_header("🎯 Tujuan beasiswa & informasi tambahan")
        tujuan = st.text_area("Tujuan pendidikan / beasiswa", p.tujuan_pendidikan, height=80)
        catatan = st.text_area("Informasi tambahan", p.catatan, height=70)
    saved = st.form_submit_button("Simpan profil", type="primary", icon=":material/save:")

if saved:
    new = StudentProfile(nama=nama.strip(), jenjang=jenjang, status_pendidikan=status, bidang_studi=bidang.strip(),
                         ipk=ipk, semester=semester, usia=usia, prestasi=prestasi.strip(), kondisi_ekonomi=ekonomi,
                         minat_studi=minat.strip(), tujuan_pendidikan=tujuan.strip(), catatan=catatan.strip())
    errors, warnings = validate_profile(new)
    for e in errors:
        st.error(e)
    if not errors:
        svc.profiles.save(new)
        st.toast("Profil tersimpan", icon="✅")
        st.success("Profil berhasil disimpan.")
        for w in warnings:
            st.warning(w)

if not p.is_empty():
    with st.popover("Hapus profil", icon=":material/delete:"):
        st.write("Profil akan dihapus dari komputer ini.")
        if st.button("Ya, hapus profil", type="primary"):
            svc.profiles.delete()
            st.rerun()
