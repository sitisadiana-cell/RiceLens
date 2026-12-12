"""
RiceLens - Aplikasi identifikasi awal penyakit daun padi (Streamlit).

Menjalankan: streamlit run app.py
Semua angka evaluasi dibaca dari results/summary.json (hasil notebook 05),
tidak ada angka yang ditulis manual di sini.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from disease_info import (BANDINGKAN_BERCAK, BANDINGKAN_REFERENSI, DISCLAIMER,
                          DISEASE_INFO, get_info)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
LOGO = ROOT / "assets" / "logo.png"

APP_NAME = "RiceLens"
LOW_CONF = 0.60          # di bawah ini tampilkan peringatan
MODEL_LABEL = {"rgb": "CNN - ruang warna RGB", "hsv": "CNN - ruang warna HSV"}

st.set_page_config(page_title=APP_NAME, page_icon="🌾", layout="wide")

# --------------------------------------------------------------------------- #
# Tema (CSS)
GREEN, GREEN_D, GREEN_L, BG = "#347A48", "#174B32", "#EAF3EC", "#F6F8F5"
st.markdown(f"""
<style>
.stApp {{ background: {BG}; color: #26352B; }}
.block-container {{
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}
[data-testid="stSidebar"] {{
    background: {GREEN_D};
    border-right: 1px solid rgba(255,255,255,.08);
}}
[data-testid="stSidebar"] * {{ color: #F5FAF5 !important; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.18); }}
h1, h2, h3 {{ color: {GREEN_D}; letter-spacing: -0.4px; }}
.hero {{
    background: linear-gradient(120deg, {GREEN_D}, {GREEN});
    color: #fff;
    padding: 34px 32px;
    border-radius: 20px;
    margin-bottom: 24px;
    box-shadow: 0 8px 24px rgba(23,75,50,.12);
}}
.hero h1 {{ color: #fff; margin: 0 0 10px 0; font-size: 2.35rem; }}
.hero p {{ color: #EAF5EA; margin: 0; line-height: 1.7; font-size: 1rem; }}
.card {{
    background: #fff;
    border: 1px solid #E3EAE2;
    border-radius: 17px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(30,60,35,.045);
    height: 100%;
}}
.card .lbl {{ color: #738075; font-size: .88rem; margin-bottom: 8px; }}
.card .val {{ color: {GREEN_D}; font-size: 1.9rem; font-weight: 750; line-height: 1.25; }}
.card .sub {{ color: #89958A; font-size: .8rem; margin-top: 6px; }}
.result {{
    background: {GREEN_L};
    border: 1px solid #D4E8D8;
    border-left: 6px solid {GREEN};
    border-radius: 15px;
    padding: 20px;
    margin: 8px 0 16px;
}}
.result .name {{ font-size: 1.6rem; font-weight: 750; color: {GREEN_D}; margin: 8px 0; }}
.notice {{
    background: #FFF8E7;
    border-left: 5px solid #E8B94E;
    border-radius: 12px;
    padding: 13px 16px;
    font-size: .9rem;
    color: #665222;
    line-height: 1.6;
}}
.tag {{
    display: inline-block;
    background: {GREEN_L};
    color: {GREEN_D};
    border-radius: 24px;
    padding: 5px 11px;
    font-size: .8rem;
    margin: 3px;
}}
div[data-testid="stFileUploader"] section {{
    border: 2px dashed #78A984;
    background: #fff;
    border-radius: 16px;
    padding: 22px;
}}
.stButton > button, .stDownloadButton > button {{
    background: {GREEN};
    color: #fff;
    border: 0;
    border-radius: 11px;
    font-weight: 600;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: {GREEN_D};
    color: #fff;
    border: 0;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    padding: 6px 9px;
    border-radius: 9px;
}}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{
    background: rgba(255,255,255,.12);
}}
@media (max-width: 768px) {{
    .block-container {{ padding: 1rem 1rem 2rem; }}
    .hero {{ padding: 24px 20px; border-radius: 16px; }}
    .hero h1 {{ font-size: 1.85rem; }}
    .hero p {{ font-size: .94rem; }}
    .card {{ padding: 15px; }}
    .card .val {{ font-size: 1.55rem; }}
}}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------- #
# Pemuat data (semua aman bila file belum ada)
# --------------------------------------------------------------------------- #
@st.cache_data
def load_class_names():
    p = ROOT / "class_names.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    s = RESULTS_DIR / "summary.json"
    if s.exists():
        return json.loads(s.read_text(encoding="utf-8")).get("class_names")
    return None


@st.cache_data
def load_summary():
    p = RESULTS_DIR / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_split():
    p = ROOT / "dataset_split.csv"
    return pd.read_csv(p) if p.exists() else None


def available_models():
    return [cs for cs in ("rgb", "hsv") if (MODELS_DIR / f"model_{cs}.keras").exists()]


@st.cache_resource(show_spinner="Memuat model...")
def load_model(color_space):
    import tensorflow as tf  # impor lambat: hanya saat model dibutuhkan
    return tf.keras.models.load_model(MODELS_DIR / f"model_{color_space}.keras", compile=False)


def predict(image_pil, color_space):
    """Memakai preprocessing yang SAMA dengan pelatihan (preprocessing.py)."""
    from preprocessing import preprocess_for_predict
    model = load_model(color_space)
    x = preprocess_for_predict(image_pil, color_space)
    return model.predict(x, verbose=0)[0]


def open_image(file):
    """Buka gambar; untuk tampilan saja, putar sesuai EXIF. Input model tetap gambar asli
    (tanpa EXIF transpose) agar sama dengan pipeline pelatihan."""
    img = Image.open(file)
    img.load()
    return img


def card(label, value, sub=""):
    return (f'<div class="card"><div class="lbl">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def pct(x):
    return f"{100 * float(x):.2f}%"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["Dashboard", "Identifikasi Penyakit", "Informasi Penyakit",
         "Perbandingan Model", "Tentang Aplikasi"]

with st.sidebar:
    if LOGO.exists():
        st.image(str(LOGO), width=90)
    st.markdown(f"## {APP_NAME}")
    st.caption("Identifikasi awal penyakit daun padi")
    st.markdown("---")
    page = st.radio("Menu", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.caption("Alat bantu identifikasi awal, bukan pengganti ahli pertanian.")

class_names = load_class_names()
summary = load_summary()
models_ok = available_models()


# --------------------------------------------------------------------------- #
# 1. Dashboard
# --------------------------------------------------------------------------- #
def page_dashboard():
    st.markdown(f'<div class="hero"><h1>🌾 {APP_NAME}</h1>'
                '<p>Identifikasi awal penyakit daun padi dari foto menggunakan CNN, '
                'dengan perbandingan ruang warna RGB dan HSV.</p></div>', unsafe_allow_html=True)

    split = load_split()
    n_img = len(split) if split is not None else None
    n_cls = len(class_names) if class_names else None
    n_mod = len(models_ok)

    c = st.columns(4)
    c[0].markdown(card("Kategori kelas", n_cls if n_cls else "-", "penyakit/hama + sehat"),
                  unsafe_allow_html=True)
    c[1].markdown(card("Jumlah gambar (setelah dedup)", f"{n_img:,}" if n_img else "-",
                       "dari dataset_split.csv"), unsafe_allow_html=True)
    c[2].markdown(card("Model tersedia", n_mod, ", ".join(m.upper() for m in models_ok) or "belum ada"),
                  unsafe_allow_html=True)
    sel = summary.get("selected_model_by_validation") if summary else None
    c[3].markdown(card("Model default", sel.upper() if sel else "-", "dipilih dari data validasi"),
                  unsafe_allow_html=True)

    st.write("")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Distribusi data per kelas dan subset")
        if split is not None and {"class_dir", "split"} <= set(split.columns):
            tab = pd.crosstab(split["class_dir"], split["split"])
            order = [s for s in ("train", "val", "test") if s in tab.columns]
            st.bar_chart(tab[order], color=["#1B5E20", "#81C784", "#F9A825"][:len(order)])
        else:
            st.info("File dataset_split.csv belum ditemukan di folder utama.")
    with right:
        st.subheader("Cara memakai")
        st.markdown(
            "1. Buka menu **Identifikasi Penyakit**.\n"
            "2. Unggah foto daun padi (atau ambil foto dengan kamera).\n"
            "3. Pilih model, lalu lihat prediksi, tingkat keyakinan, dan 3 kemungkinan teratas.\n"
            "4. Baca menu **Informasi Penyakit** untuk ciri-cirinya."
        )
        st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)

    if summary:
        st.subheader("Ringkasan hasil pengujian")
        tm = summary.get("test_metrics", {})
        rows = [{"Model": cs.upper(), "Akurasi": pct(m.get("accuracy", np.nan)),
                 "F1 macro": f"{m.get('f1_macro', np.nan):.4f}"} for cs, m in tm.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Data uji: {summary.get('n_test')} gambar yang tidak dipakai untuk pelatihan "
                   "maupun pemilihan model. Detail di menu Perbandingan Model.")


# --------------------------------------------------------------------------- #
# 2. Identifikasi
# --------------------------------------------------------------------------- #
def show_prediction(img, probs, cs):
    order = np.argsort(probs)[::-1]
    top = int(order[0])
    name = class_names[top]
    info = get_info(name)
    conf = float(probs[top])

    col_img, col_res = st.columns([2, 3])
    with col_img:
        st.image(ImageOps.exif_transpose(img).convert("RGB"), caption="Gambar yang dianalisis",
                 width="stretch")
    with col_res:
        st.markdown(f'<div class="result"><div class="lbl">Prediksi ({MODEL_LABEL[cs]})</div>'
                    f'<div class="name">{info["nama"]}</div>'
                    f'<div>{info["nama_inggris"]} &nbsp;·&nbsp; <b>Keyakinan {pct(conf)}</b></div></div>',
                    unsafe_allow_html=True)
        if conf < LOW_CONF:
            st.warning("Keyakinan model rendah. Hasil ini kurang dapat diandalkan; coba foto yang "
                       "lebih jelas (satu daun, cahaya cukup, fokus pada bagian bergejala) atau "
                       "tanyakan ke ahli.")
        st.markdown("**3 kemungkinan teratas**")
        for k in order[:3]:
            st.progress(float(probs[k]), text=f"{get_info(class_names[int(k)])['nama']} - {pct(probs[k])}")
        st.caption("Model hanya mengenal 10 kategori dan tidak punya kelas 'bukan daun padi'. "
                   "Foto selain daun padi tetap akan diberi salah satu kelas, kadang dengan "
                   "keyakinan tinggi, jadi keyakinan bukan jaminan kebenaran.")
        st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader(f"Tentang: {info['nama']}")
    render_disease(name, expanded_refs=False)
    if name in ("brown_spot", "narrow_brown_spot", "leaf_blast"):
        st.info("Kategori ini termasuk yang sering tertukar oleh model pada pengujian "
                "(lihat menu Perbandingan Model). Bandingkan ciri pada tabel di menu Informasi Penyakit.")


def page_identifikasi():
    st.title("Identifikasi Penyakit")
    if not class_names:
        st.error("class_names.json tidak ditemukan di folder utama RiceLens.")
        return
    if not models_ok:
        st.error("Belum ada model di folder `models/`. Letakkan `model_rgb.keras` dan/atau "
                 "`model_hsv.keras` di sana.")
        return

    default = summary.get("selected_model_by_validation") if summary else None
    default = default if default in models_ok else models_ok[0]
    cs = st.radio("Model", models_ok, index=models_ok.index(default), horizontal=True,
                  format_func=lambda c: MODEL_LABEL[c] + (" (default, dipilih dari validasi)" if c == default else ""))

    tab_up, tab_cam = st.tabs(["📁 Unggah gambar", "📷 Kamera"])
    img = None
    with tab_up:
        f = st.file_uploader("Pilih foto daun padi (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])
        if f is not None:
            try:
                img = open_image(f)
            except Exception:
                st.error("File tidak dapat dibaca sebagai gambar. Coba file lain.")
    with tab_cam:
        st.caption("Kamera di HP hanya berfungsi lewat HTTPS atau localhost. "
                   "Di laptop sendiri (localhost) biasanya langsung bisa.")
        shot = st.camera_input("Ambil foto daun")
        if shot is not None:
            try:
                img = open_image(shot)
            except Exception:
                st.error("Foto dari kamera tidak dapat dibaca.")

    if img is None:
        st.markdown('<div class="notice">Tips: foto satu daun dengan cahaya cukup, fokus pada '
                    'bagian yang bergejala, latar sederhana.</div>', unsafe_allow_html=True)
        return

    with st.spinner("Menganalisis gambar..."):
        try:
            probs = predict(img, cs)
        except Exception as e:  # tampilkan pesan yang bisa ditindaklanjuti
            st.error(f"Gagal melakukan prediksi: {e}")
            return
    if len(probs) != len(class_names):
        st.error("Jumlah kelas model tidak sama dengan class_names.json. Pastikan keduanya "
                 "berasal dari proses pelatihan yang sama.")
        return
    show_prediction(img, probs, cs)


# --------------------------------------------------------------------------- #
# 3. Informasi penyakit
# --------------------------------------------------------------------------- #
def render_disease(key, expanded_refs=True):
    info = get_info(key)
    st.markdown(f'<span class="tag">{info["jenis"]}</span>'
                f'<span class="tag">Penyebab: {info["penyebab"]}</span>', unsafe_allow_html=True)
    if info["deskripsi"]:
        st.write(info["deskripsi"])
    if info["ciri"]:
        st.markdown("**Ciri-ciri pada tanaman**")
        for c in info["ciri"]:
            st.markdown(f"- {c}")
    if info["catatan"]:
        st.caption(info["catatan"])
    if info["referensi"]:
        with st.expander("Referensi", expanded=expanded_refs):
            for r in info["referensi"]:
                st.markdown(f"- [{r['judul']}]({r['url']})")


def page_info():
    st.title("Informasi Penyakit")
    st.caption("Informasi edukatif yang diparafrasekan dari sumber yang dicantumkan. "
               "Bukan panduan pengendalian atau pengobatan.")
    keys = class_names or list(DISEASE_INFO.keys())
    for k in keys:
        info = get_info(k)
        with st.expander(f"{info['nama']}  ·  {info['ringkas']}"):
            render_disease(k)
    st.subheader("Membedakan tiga bercak yang sering tertukar")
    st.dataframe(pd.DataFrame(BANDINGKAN_BERCAK).rename(columns={
        "kategori": "Kategori", "bentuk": "Bentuk", "ukuran": "Ukuran lesi",
        "ciri_lain": "Ciri lain"}), hide_index=True, width="stretch")
    st.caption("Sumber: " + "; ".join(BANDINGKAN_REFERENSI) + ".")


# --------------------------------------------------------------------------- #
# 4. Perbandingan model
# --------------------------------------------------------------------------- #
def page_compare():
    st.title("Perbandingan Model RGB vs HSV")
    if not summary:
        st.warning("File `results/summary.json` belum ada. Jalankan notebook 05 lalu salin "
                   "folder `results` ke folder utama RiceLens.")
        return
    st.caption(f"Semua angka berasal dari eksperimen yang dijalankan (data uji {summary.get('n_test')} "
               f"gambar, data validasi {summary.get('n_val')} gambar).")

    names = {"accuracy": "Akurasi", "precision_macro": "Precision (macro)",
             "recall_macro": "Recall (macro)", "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)"}

    def table(block):
        d = summary.get(block, {})
        if not d:
            return None
        df = pd.DataFrame(d).T
        df = df[[c for c in names if c in df.columns]].rename(columns=names)
        df.index = [i.upper() for i in df.index]
        return df

    t_test, t_val = table("test_metrics"), table("val_metrics")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Data uji")
        if t_test is not None:
            st.dataframe(t_test.style.format("{:.4f}"), width="stretch")
    with c2:
        st.subheader("Data validasi")
        if t_val is not None:
            st.dataframe(t_val.style.format("{:.4f}"), width="stretch")
    sel = summary.get("selected_model_by_validation")
    if sel:
        st.info(f"Model default aplikasi: **{sel.upper()}**, dipilih berdasarkan data validasi "
                "(bukan data uji).")

    st.subheader("Uji signifikansi perbedaan")
    mc, bs = summary.get("mcnemar") or {}, summary.get("bootstrap_accuracy_diff_rgb_minus_hsv") or {}
    c = st.columns(3)
    if "p_value" in mc:
        c[0].markdown(card("McNemar (p-value)", f"{mc['p_value']:.4f}",
                           f"RGB benar & HSV salah: {mc.get('A_benar_B_salah', '-')}; "
                           f"RGB salah & HSV benar: {mc.get('A_salah_B_benar', '-')}"),
                      unsafe_allow_html=True)
    if "diff_accuracy_A_minus_B" in bs:
        c[1].markdown(card("Selisih akurasi RGB - HSV", f"{bs['diff_accuracy_A_minus_B']:+.4f}",
                           f"CI 95% [{bs['ci95_low']:+.4f}, {bs['ci95_high']:+.4f}]"),
                      unsafe_allow_html=True)
        crosses = bs["ci95_low"] <= 0 <= bs["ci95_high"]
        p_ok = mc.get("p_value", 1) < 0.05
        c[2].markdown(card("Kesimpulan statistik",
                           "Tidak signifikan" if (crosses and not p_ok) else "Lihat angka",
                           "interval mencakup 0 dan p ≥ 0,05" if (crosses and not p_ok)
                           else "interpretasikan sesuai angka"), unsafe_allow_html=True)
    st.caption("Selisih kecil pada satu kali pelatihan (satu seed) belum cukup untuk menyatakan "
               "satu ruang warna lebih baik dari yang lain.")

    st.subheader("Grafik dan matriks konfusi")
    files = [("chart_accuracy.png", "Akurasi"), ("chart_prf.png", "Precision/Recall/F1"),
             ("chart_f1_per_class.png", "F1 per kelas"), ("training_curves.png", "Kurva pelatihan"),
             ("confusion_matrix_rgb.png", "Matriks konfusi RGB"),
             ("confusion_matrix_hsv.png", "Matriks konfusi HSV")]
    shown = False
    for i in range(0, len(files), 2):
        cols = st.columns(2)
        for col, (fn, cap) in zip(cols, files[i:i + 2]):
            p = RESULTS_DIR / fn
            if p.exists():
                col.image(str(p), caption=cap, width="stretch")
                shown = True
    if not shown:
        st.info("Gambar hasil belum ada di folder results.")

    for cs in ("rgb", "hsv"):
        p = RESULTS_DIR / f"classification_report_{cs}.csv"
        if p.exists():
            with st.expander(f"Laporan per kelas - {cs.upper()}"):
                st.dataframe(pd.read_csv(p, index_col=0), width="stretch")


# --------------------------------------------------------------------------- #
# 5. Tentang
# --------------------------------------------------------------------------- #
def page_about():
    st.title("Tentang Aplikasi")
    st.markdown(f"""
**{APP_NAME}** dibuat untuk Tugas Besar Pengolahan Citra Digital, dengan judul penelitian
*Analisis Pengaruh Ruang Warna RGB dan HSV terhadap Kinerja Convolutional Neural Network (CNN)
untuk Klasifikasi Penyakit Daun Padi*.

**Cara kerja singkat**
1. Gambar diubah ukurannya menjadi 128 × 128 piksel.
2. Untuk model RGB, nilai piksel dibagi 255. Untuk model HSV, gambar dikonversi ke HSV
   (OpenCV) lalu dinormalisasi ke rentang 0-1.
3. CNN (3 blok konvolusi) menghasilkan peluang untuk 10 kategori.

**Dataset:** *A Rice Leaf Disease Image Dataset for Multi-Class* (Mendeley Data), 10 kategori.
Pembagian data dibuat berbasis kelompok gambar yang mirip agar gambar hasil augmentasi tidak
bocor antara data latih dan data uji.

**Keterbatasan**
- Model dilatih pada satu seed per ruang warna.
- Gambar diubah ke 128 × 128 tanpa mempertahankan rasio aspek.
- Dataset berisi banyak gambar hasil augmentasi; pengelompokan tidak menjamin nol kebocoran.
- Kategori `leaf_blast` dan `brown_spot` paling sulit; foto kamera/HP dapat memberi hasil
  lebih rendah daripada data uji.

> {DISCLAIMER}
""")
    st.caption("Teknologi: Python, TensorFlow/Keras, OpenCV, Streamlit.")


{"Dashboard": page_dashboard, "Identifikasi Penyakit": page_identifikasi,
 "Informasi Penyakit": page_info, "Perbandingan Model": page_compare,
 "Tentang Aplikasi": page_about}[page]()
