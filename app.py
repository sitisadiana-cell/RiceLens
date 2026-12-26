"""
RiceLens - Aplikasi identifikasi awal penyakit daun padi (Streamlit).

Menjalankan: streamlit run app.py
Semua angka evaluasi dibaca dari results/summary.json (hasil notebook 05),
tidak ada angka yang ditulis manual di sini.
"""
import json
import base64
from datetime import datetime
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

st.set_page_config(page_title=APP_NAME, page_icon=str(LOGO), layout="wide", initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Identitas visual RiceLens — UI only, alur analisis tetap dipertahankan
# --------------------------------------------------------------------------- #
GREEN, GREEN_D, GREEN_L, BG = "#176B4D", "#104B38", "#E8F3EC", "#F6F8F3"
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--forest:#103F35;--emerald:#176B50;--sage:#A8C5A0;--ivory:#F7F5EC;--gold:#D8B66A;--ink:#18352D;--muted:#71847B;--line:#E4E9DF}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(circle at 85% 0%,#edf3e8 0%,transparent 32%),var(--ivory);color:var(--ink)}
h1,h2,h3,h4{font-family:'Manrope',sans-serif!important;letter-spacing:-.04em;color:var(--forest)}
h1{font-weight:800!important}
[data-testid="stHeader"]{background:rgba(247,245,236,.78);backdrop-filter:blur(14px)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#103F35 0%,#155744 60%,#1A6650 100%);border-right:1px solid rgba(255,255,255,.08)}
[data-testid="stSidebar"] *{color:#F5F6EF!important}
[data-testid="stSidebar"] [data-testid="stImage"] img{border-radius:50%!important;border:3px solid #E7C778;box-shadow:0 12px 32px #061f193b;object-fit:cover;aspect-ratio:1/1}
[data-testid="stSidebar"] [data-testid="stImage"]{display:flex;justify-content:center}
[data-testid="stSidebar"] [data-testid="stImage"] img{width:112px!important;height:112px!important}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.8rem .9rem;border-radius:14px;margin:.18rem 0;transition:all .25s ease}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:#ffffff18;transform:translateX(5px)}
[data-testid="stSidebar"] hr{border-color:#ffffff24}
.block-container{max-width:1500px;padding:2rem clamp(1rem,3vw,3.4rem) 4rem}
.hero{background:linear-gradient(115deg,#103F35 0%,#176B50 58%,#4C8B68 100%);color:#fff;padding:clamp(28px,4vw,54px);border-radius:30px;margin:0 0 26px;box-shadow:0 22px 55px #103f3524;position:relative;overflow:hidden}
.hero:after{content:"";position:absolute;width:300px;height:300px;border:1px solid #ffffff26;border-radius:50%;right:-80px;top:-130px;box-shadow:0 0 0 34px #ffffff09,0 0 0 70px #ffffff08}
.hero h1{color:white!important;font-size:clamp(2.1rem,4vw,3.2rem);margin:.35rem 0 .65rem}
.hero p{color:#f1f5ee;font-size:1.02rem;line-height:1.8;max-width:850px}
.card,.rl-intro-card{background:#fff;border:1px solid var(--line);border-radius:22px;padding:23px;box-shadow:0 12px 32px #18352d0c;transition:transform .28s ease,box-shadow .28s ease}
.card:hover,.rl-intro-card:hover{transform:translateY(-6px);box-shadow:0 20px 42px #18352d18}
.card .lbl{color:var(--muted);font-size:.8rem;font-weight:700;letter-spacing:.04em}
.card .val{color:var(--forest);font:800 2rem 'Manrope',sans-serif;line-height:1.4}
.card .sub{color:#89968e;font-size:.78rem;margin-top:4px}
.result{background:linear-gradient(130deg,#e7f0e6,#fffdf6);border:1px solid #dbe7d8;border-left:5px solid var(--emerald);border-radius:20px;padding:24px;margin:8px 0 16px;box-shadow:0 12px 30px #103f3510}
.result .name{font:800 1.7rem 'Manrope',sans-serif;color:var(--forest)}
.notice{background:#fff8e8;border:1px solid #efe2bf;border-left:4px solid var(--gold);border-radius:16px;padding:15px 18px;color:#68582e;line-height:1.7}
.tag{display:inline-block;background:#edf3e9;color:#176044;border:1px solid #dce8d8;border-radius:99px;padding:6px 12px;font-size:.78rem;font-weight:700;margin:0 5px 7px 0}
.stButton>button,.stDownloadButton>button{background:linear-gradient(115deg,#176B50,#238263);color:white;border:0;border-radius:14px;min-height:3rem;font-weight:700;padding:.65rem 1.4rem;box-shadow:0 8px 20px #176b5025;transition:all .22s ease}
.stButton>button:hover,.stDownloadButton>button:hover{background:#103F35;color:#fff;transform:translateY(-3px);box-shadow:0 13px 26px #103f3535}
div[data-testid="stTabs"] button{font-weight:700;border-radius:12px 12px 0 0}
div[data-testid="stExpander"]{background:#ffffffc9;border:1px solid var(--line);border-radius:17px;overflow:hidden}
[data-testid="stDataFrame"],[data-testid="stTable"]{border-radius:16px;overflow:hidden}
[data-testid="stProgressBar"]>div>div{background:linear-gradient(90deg,#176B50,#D8B66A)}
.rl-kicker{color:#b28d3d;font-size:.73rem;font-weight:800;letter-spacing:.19em;text-transform:uppercase}
.rl-intro-card{height:100%;padding:26px}
.rl-intro-card h3{margin:.55rem 0}
.rl-pill{display:inline-flex;background:#ffffff20;border:1px solid #ffffff55;padding:9px 15px;border-radius:99px;color:white;font-size:.83rem;backdrop-filter:blur(10px)}
.rl-cover{height:calc(100vh - 2.2rem);min-height:660px;width:100%;border-radius:0;overflow:hidden;position:relative;display:flex;align-items:center;padding:clamp(30px,8vw,120px);background:#103f35}
.rl-cover-slides img{image-rendering:auto;filter:saturate(1.08) contrast(1.04)}
.rl-cover-logo{background:#064326;padding:0;object-fit:cover;clip-path:circle(50% at 50% 50%)}
.rl-cover-content{max-width:820px}
.rl-cover-content h1{max-width:780px;text-wrap:balance}
.rl-cover-content p{max-width:650px}
.block-container{position:relative}
.st-key-cover_cta{
    position:fixed!important; z-index:2147483000!important;
    left:50vw!important; bottom:30px!important;
    transform:translateX(-50%)!important;
    width:min(390px,calc(100vw - 40px))!important;
    margin:0!important; padding:0!important;
    pointer-events:auto!important;
}
.st-key-cover_cta, .st-key-cover_cta *{pointer-events:auto!important}
.st-key-cover_cta .stButton,
.st-key-cover_cta .stButton>div{width:100%!important}
.st-key-cover_cta .stButton>button{
    position:relative!important; z-index:2147483001!important;
    width:100%!important; min-height:3.8rem!important;
    background:linear-gradient(110deg,#E7C778,#F5E2A9)!important;
    color:#123F32!important; border:1px solid #fff5!important;
    border-radius:999px!important; font-size:1rem!important;
    font-weight:850!important; box-shadow:0 16px 42px #0008!important;
    cursor:pointer!important; pointer-events:auto!important;
}
.st-key-cover_cta .stButton>button:hover{
    transform:translateY(-3px) scale(1.015)!important;
    box-shadow:0 20px 48px #0009!important;
}
@media(max-width:760px){
  .st-key-cover_cta{bottom:22px!important;width:calc(100vw - 42px)!important}
}
[data-testid="stCameraInput"]{max-width:620px;margin:0 auto;border:1px solid var(--line);border-radius:24px;padding:18px;background:#fff;box-shadow:0 18px 45px #18352d12}
[data-testid="stCameraInput"] button{display:block;margin:12px auto!important;border-radius:999px!important;min-width:220px!important;min-height:3.2rem!important}
[data-testid="stFileUploader"]{max-width:760px;margin:0 auto;border:1px dashed #7DAE91;border-radius:24px;padding:18px;background:#ffffffb8}
.rl-photo-frame{background:#fff;border:1px solid var(--line);border-radius:24px;padding:12px;box-shadow:0 16px 38px #18352d12}
.rl-photo-frame img{width:100%;height:auto;max-height:520px;object-fit:contain;border-radius:16px}
.rl-photo-caption{font-size:.82rem;color:#71847B;text-align:center;padding:9px 4px 2px}
.st-key-cover_cta [data-testid="stHorizontalBlock"]{gap:0}
.rl-cover-slides,.rl-cover-slides img{position:absolute;inset:0;width:100%;height:100%}
.rl-cover-slides img{object-fit:cover;opacity:0;animation:slideFade 18s infinite;transform:scale(1.04)}
.rl-cover-slides img:nth-child(1){animation-delay:0s}.rl-cover-slides img:nth-child(2){animation-delay:3s}.rl-cover-slides img:nth-child(3){animation-delay:6s}.rl-cover-slides img:nth-child(4){animation-delay:9s}.rl-cover-slides img:nth-child(5){animation-delay:12s}.rl-cover-slides img:nth-child(6){animation-delay:15s}
@keyframes slideFade{0%{opacity:0;transform:scale(1.08)}4%{opacity:1}16%{opacity:1}20%{opacity:0;transform:scale(1)}100%{opacity:0}}
.rl-cover:after{content:"";position:absolute;inset:0;background:linear-gradient(90deg,#071f19e8 0%,#09291ec2 43%,#0b2a1d38 100%),linear-gradient(0deg,#071f1966,transparent 55%);z-index:1}
.rl-cover-content{position:relative;z-index:2;max-width:780px;color:white;animation:rise .9s ease both}
.rl-cover-logo{width:100px;height:100px;object-fit:cover;border-radius:50%;border:3px solid #f4dfaa;box-shadow:0 14px 38px #0005}
.rl-cover-content h1{color:#fff!important;font-size:clamp(3rem,7vw,6.2rem);line-height:1.01;margin:.6rem 0 1.2rem}
.rl-cover-content p{color:#f3f5ef;font-size:clamp(1rem,1.5vw,1.18rem);line-height:1.85;max-width:680px}
.rl-cover-foot{position:absolute;z-index:2;bottom:28px;right:clamp(22px,5vw,70px);color:#fff9;font-size:.78rem;letter-spacing:.12em}
@keyframes rise{from{opacity:0;transform:translateY(24px)}to{opacity:1;transform:translateY(0)}}
@keyframes fadein{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
[data-testid="stMainBlockContainer"]{animation:fadein .55s ease both}
@media(max-width:760px){.block-container{padding:1rem 1rem 2rem}.hero{border-radius:22px;padding:25px}.rl-cover{height:calc(100vh - 1rem);min-height:600px;padding:25px}.rl-cover-content h1{font-size:3.1rem}.rl-cover-logo{width:78px;height:78px}}
body.rl-dark .stApp{background:radial-gradient(circle at 85% 0%,#183b31 0%,transparent 34%),#101d19!important;color:#e9f1e9!important}
body.rl-dark h1,body.rl-dark h2,body.rl-dark h3,body.rl-dark h4{color:#e6f0e8!important}
body.rl-dark [data-testid="stHeader"]{background:#101d19dd!important}
body.rl-dark .card,body.rl-dark .rl-intro-card,body.rl-dark [data-testid="stExpander"],body.rl-dark [data-testid="stCameraInput"],body.rl-dark [data-testid="stFileUploader"]{background:#1a2b24!important;border-color:#31483d!important;color:#e7eee8!important}
body.rl-dark .card .lbl,body.rl-dark .card .sub,body.rl-dark .rl-intro-card p{color:#b6c8bc!important}
body.rl-dark .card .val{color:#e8d49a!important}
body.rl-dark .result{background:linear-gradient(130deg,#1d382c,#24372d)!important;border-color:#3d5d49!important}
body.rl-dark .result .name{color:#f1e4b8!important}
body.rl-dark .notice{background:#352f1e!important;border-color:#79663b!important;color:#f0dfb0!important}
body.rl-dark [data-testid="stMarkdownContainer"] p,body.rl-dark [data-testid="stMarkdownContainer"] li,body.rl-dark label{color:#dce8df}
body.rl-dark [data-testid="stDataFrame"],body.rl-dark [data-testid="stTable"]{filter:brightness(.88)}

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
# --------------------------------------------------------------------------- #
# Cover pembuka + pengenalan aplikasi sebelum dashboard
# --------------------------------------------------------------------------- #
def asset_data_uri(path):
    raw = Path(path).read_bytes()
    ext = Path(path).suffix.lower()
    mime = "image/webp" if ext == ".webp" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def page_cover():
    st.markdown("""<style>
    /* Full-screen cover: no clipped logo, no floating white header, no detached CTA. */
    [data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none!important}
    [data-testid="stMainBlockContainer"],.block-container{max-width:none!important;padding:0!important;margin:0!important}
    .stApp,.stAppViewContainer,.main{min-height:100vh!important}
    .rl-cover{height:100vh;height:100svh;min-height:640px;margin:0!important;padding:clamp(34px,7vh,76px) clamp(28px,8vw,116px) 112px!important;border-radius:0!important;box-sizing:border-box;display:flex;align-items:center;justify-content:flex-start}
    .rl-cover-content{width:min(100%,1000px);max-width:1000px!important;padding:0!important;margin:0!important;animation:rise .85s cubic-bezier(.2,.7,.2,1) both}
    .rl-cover-logo{display:block!important;width:96px!important;height:96px!important;min-width:96px;min-height:96px;border-radius:50%!important;object-fit:cover!important;object-position:center;border:3px solid #f0d28a;box-shadow:0 12px 34px #031b14a8,0 0 0 7px #ffffff18;clip-path:circle(50% at 50% 50%);margin:0 0 22px!important}
    .rl-cover-content .rl-kicker{margin:0 0 22px!important;font-size:.76rem!important;letter-spacing:.22em!important}
    .rl-cover-content h1{max-width:960px!important;width:100%;font-size:clamp(3.15rem,5.45vw,5.35rem)!important;line-height:1.035!important;letter-spacing:-.065em!important;margin:0 0 24px!important;text-wrap:balance}
    .rl-cover-content p{max-width:690px!important;font-size:clamp(1rem,1.25vw,1.15rem)!important;line-height:1.8!important;margin:0 0 23px!important}
    .rl-cover-foot{bottom:34px!important;right:clamp(24px,5vw,70px)!important;font-size:.68rem!important;letter-spacing:.17em!important}
    .st-key-cover_cta{position:absolute!important;z-index:20!important;left:50%!important;bottom:30px!important;transform:translateX(-50%)!important;width:min(390px,calc(100vw - 44px))!important;margin:0!important;padding:0!important}
    .st-key-cover_cta .stButton{width:100%!important;margin:0!important}
    .st-key-cover_cta .stButton>button{width:100%!important;min-height:62px!important;border-radius:999px!important;font-size:1.02rem!important;font-weight:800!important;letter-spacing:.015em!important;color:#123c2e!important;background:linear-gradient(115deg,#f3d98f 0%,#f9e9b8 48%,#e8c66e 100%)!important;border:1px solid #fff8!important;box-shadow:0 14px 38px #031b1480, inset 0 1px 0 #ffffffb8!important;text-shadow:none!important;transition:transform .22s ease,box-shadow .22s ease!important}
    .st-key-cover_cta .stButton>button:hover{transform:translateY(-3px)!important;box-shadow:0 20px 44px #031b1499!important}
    .rl-cover-slides img{object-position:center 52%!important;filter:saturate(1.08) contrast(1.06)!important}
    .rl-cover:after{background:linear-gradient(90deg,rgba(3,29,21,.88) 0%,rgba(5,42,29,.72) 42%,rgba(5,38,27,.22) 100%),linear-gradient(0deg,rgba(3,25,18,.48),transparent 48%)!important}
    @media(max-width:760px){.rl-cover{min-height:620px;padding:34px 25px 112px!important}.rl-cover-logo{width:78px!important;height:78px!important;min-width:78px;min-height:78px}.rl-cover-content h1{font-size:clamp(2.8rem,10vw,4rem)!important;line-height:1.06!important}.rl-cover-content p{font-size:.98rem!important}.rl-cover-foot{display:none}}
    @media(max-height:720px) and (min-width:761px){.rl-cover{padding-top:24px!important;padding-bottom:95px!important}.rl-cover-logo{width:76px!important;height:76px!important;min-width:76px;min-height:76px;margin-bottom:14px!important}.rl-cover-content .rl-kicker{margin-bottom:12px!important}.rl-cover-content h1{font-size:clamp(2.8rem,5vw,4.5rem)!important;margin-bottom:14px!important}.rl-cover-content p{margin-bottom:14px!important}}
    </style>""", unsafe_allow_html=True)
    slide_names = ["harvest", "rice_leaves", "terraces", "farmer_care", "golden_rice", "paddy_walk"]
    slide_tags = []
    for name in slide_names:
        path = ROOT / "assets" / f"cover_{name}.webp"
        if path.exists():
            uri = asset_data_uri(path)
            slide_tags.append(f'<img src="{uri}" alt="Panorama pertanian RiceLens">')
    slides_html = "".join(slide_tags)
    logo_uri = asset_data_uri(LOGO)
    is_en = st.session_state.get("rl_language", "ID") == "EN"
    cover_title = "Smarter rice care.<br>Starts with one leaf." if is_en else "Rawat padi lebih cerdas.<br>Mulai dari satu daun."
    cover_desc = ("Understand rice leaf conditions earlier with image processing and AI. Practical analysis, clear information, right in your browser." if is_en else "Kenali kondisi daun padi lebih awal melalui teknologi pengolahan citra dan kecerdasan buatan. Analisis praktis, informasi terarah, langsung dari browser.")
    st.markdown(f"""
    <section class="rl-cover">
      <div class="rl-cover-slides">{slides_html}</div>
      <div class="rl-cover-content">
        <img class="rl-cover-logo" src="{logo_uri}" alt="Logo RiceLens">
        <div class="rl-kicker" style="margin-top:25px;color:#E8CD8D">RICE LEAF INTELLIGENCE · AI AGRICULTURE</div>
        <h1>{cover_title}</h1>
        <p>{cover_desc}</p>
        <span class="rl-pill">CNN · RGB & HSV · Rice leaf analysis</span>
      </div>
      <div class="rl-cover-foot">GROW WITH KNOWLEDGE · RICELENS</div>
    </section>
    """, unsafe_allow_html=True)
    with st.container(key="cover_cta"):
        clicked = st.button(
            "EXPLORE RICELENS  →" if st.session_state.get("rl_language", "ID") == "EN" else "JELAJAHI RICELENS  →",
            use_container_width=True,
            key="cover_continue",
            type="primary",
        )
        if clicked:
            st.session_state["rl_intro_seen"] = True
            st.rerun()


def page_introduction():
    is_en = st.session_state.get("rl_language", "ID") == "EN"
    st.markdown('<div class="rl-kicker">About RiceLens</div>' if is_en else '<div class="rl-kicker">Mengenal RiceLens</div>', unsafe_allow_html=True)
    st.title("Smarter technology for rice plant health" if is_en else "Teknologi cerdas untuk kesehatan tanaman padi")
    st.markdown("RiceLens helps identify early symptoms on rice leaves from photos. Upload an image or use your camera, explore disease information, and compare analysis using two color-space approaches." if is_en else "RiceLens membantu mengenali gejala pada daun padi melalui foto. Unggah gambar atau gunakan kamera, pelajari informasi penyakit, lalu lihat perbandingan hasil analisis dengan dua pendekatan warna.")
    st.write("")
    a,b,c = st.columns(3)
    with a:
        st.markdown('<div class="rl-intro-card"><div class="rl-kicker">01 · ANALYSIS</div><h3>Leaf photo analysis</h3><p>Upload a rice leaf image or use your camera to receive a predicted category.</p></div>' if is_en else '<div class="rl-intro-card"><div class="rl-kicker">01 · IDENTIFIKASI</div><h3>Analisis foto daun</h3><p>Unggah gambar daun padi atau gunakan kamera untuk memperoleh prediksi kategori.</p></div>',unsafe_allow_html=True)
    with b:
        st.markdown('<div class="rl-intro-card"><div class="rl-kicker">02 · LEARN</div><h3>Understand symptoms</h3><p>Explore the characteristics of disease and pest categories available in the app.</p></div>' if is_en else '<div class="rl-intro-card"><div class="rl-kicker">02 · INFORMASI</div><h3>Kenali gejalanya</h3><p>Pelajari karakteristik kategori penyakit dan hama yang tersedia pada aplikasi.</p></div>',unsafe_allow_html=True)
    with c:
        st.markdown('<div class="rl-intro-card"><div class="rl-kicker">03 · EVALUATE</div><h3>Compare models</h3><p>Review CNN model evaluation in RGB and HSV color spaces.</p></div>' if is_en else '<div class="rl-intro-card"><div class="rl-kicker">03 · EVALUASI</div><h3>Bandingkan model</h3><p>Lihat hasil evaluasi model CNN pada ruang warna RGB dan HSV.</p></div>',unsafe_allow_html=True)
    st.write("")
    st.markdown('<div class="hero"><div class="rl-kicker" style="color:#F0D28A">EASY ACCESS</div><h1>Ready in your browser.</h1><p>RiceLens is web-based and works in a browser on laptops and phones. No installation is required.</p></div>' if is_en else '<div class="hero"><div class="rl-kicker" style="color:#F0D28A">AKSES MUDAH</div><h1>Langsung dari browser.</h1><p>RiceLens berbasis web sehingga dapat digunakan melalui browser pada laptop maupun ponsel tanpa perlu memasang aplikasi tambahan. Cukup buka alamat web yang disediakan.</p></div>',unsafe_allow_html=True)
    st.markdown('<div class="notice">Catatan: hasil RiceLens merupakan prediksi awal berbasis model CNN, bukan pengganti diagnosis ahli pertanian. Untuk memastikan kondisi tanaman dan penanganannya, konsultasikan dengan penyuluh atau ahli perlindungan tanaman.</div>',unsafe_allow_html=True)
    st.write("")
    _, center, _ = st.columns([1,1.1,1])
    with center:
        if st.button("Go to Dashboard  →" if is_en else "Masuk ke Dashboard  →", use_container_width=True, key="intro_dashboard"):
            st.session_state["rl_app_entered"] = True
            st.rerun()


if not st.session_state.get("rl_app_entered", False):
    if st.session_state.get("rl_intro_seen", False):
        page_introduction()
    else:
        page_cover()
    st.stop()


# --------------------------------------------------------------------------- #
# Navigasi aplikasi
# --------------------------------------------------------------------------- #
PAGES = ["Dashboard", "Identifikasi Penyakit", "Informasi Penyakit",
         "Perbandingan Model", "Tentang Aplikasi"]

with st.sidebar:
    st.image(str(LOGO), width=112)
    st.markdown("## RiceLens")
    st.caption("RICE LEAF INTELLIGENCE")
    st.markdown("---")
    lang = st.segmented_control("Language / Bahasa", options=["ID", "EN"], default="ID", key="rl_language")
    dark = st.toggle("Mode gelap / Dark mode", value=False, key="rl_dark_mode")
    if dark:
        st.markdown('<style>.stApp{background:#101d19!important;color:#e9f1e9!important} h1,h2,h3,h4{color:#e6f0e8!important} .card,.rl-intro-card,[data-testid="stExpander"],[data-testid="stCameraInput"],[data-testid="stFileUploader"]{background:#1a2b24!important;border-color:#31483d!important;color:#e7eee8!important} .card .val{color:#e8d49a!important} .result{background:#1d382c!important;color:#e7eee8!important} .notice{background:#352f1e!important;color:#f0dfb0!important} [data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,label{color:#dce8df!important}</style>', unsafe_allow_html=True)
    st.markdown("---")
    if st.button("← Halaman pengenalan" if lang == "ID" else "← Introduction", use_container_width=True):
        st.session_state["rl_app_entered"] = False
        st.session_state["rl_intro_seen"] = True
        st.rerun()
    page_labels = {"Dashboard": "Dashboard" if lang == "ID" else "Overview",
                   "Identifikasi Penyakit": "Identifikasi Penyakit" if lang == "ID" else "Leaf Analysis",
                   "Informasi Penyakit": "Informasi Penyakit" if lang == "ID" else "Disease Guide",
                   "Perbandingan Model": "Perbandingan Model" if lang == "ID" else "Model Comparison",
                   "Tentang Aplikasi": "Tentang Aplikasi" if lang == "ID" else "About RiceLens"}
    selected_label = st.radio("Menu utama", list(page_labels.values()), label_visibility="collapsed")
    page = next(k for k,v in page_labels.items() if v == selected_label)

class_names = load_class_names()
summary = load_summary()
models_ok = available_models()


# --------------------------------------------------------------------------- #
# 1. Dashboard
# --------------------------------------------------------------------------- #
def page_dashboard():
    st.markdown(f'<div class="hero"><div class="rl-kicker" style="color:#F0D28A">Rice leaf intelligence</div><h1>{APP_NAME}</h1>'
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
        st.subheader("Cara memakai" if st.session_state.get('rl_language','ID') == 'ID' else "How to use")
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
def offer_pdf(img, probs, cs):
    """Tombol unduh laporan PDF untuk hasil prediksi yang sedang tampil."""
    try:
        from report_pdf import build_report
        pdf = build_report(img, probs, class_names, MODEL_LABEL[cs], low_conf=LOW_CONF, app_name=APP_NAME)
    except ImportError:
        st.caption("Fitur PDF butuh paket reportlab. Jalankan `pip install reportlab`, "
                   "lalu mulai ulang aplikasi.")
        return
    except Exception as e:
        st.caption(f"Laporan PDF tidak dapat dibuat: {e}")
        return
    nama = datetime.now().strftime("RiceLens_hasil_%Y%m%d_%H%M%S.pdf")
    st.download_button("Unduh Hasil Identifikasi (PDF)", data=pdf, file_name=nama,
                       mime="application/pdf", key="unduh_pdf")


def show_prediction(img, probs, cs):
    order = np.argsort(probs)[::-1]
    top = int(order[0])
    name = class_names[top]
    info = get_info(name)
    conf = float(probs[top])

    col_img, col_res = st.columns([2, 3])
    with col_img:
        st.markdown('<div class="rl-photo-frame">', unsafe_allow_html=True)
        st.image(ImageOps.exif_transpose(img).convert("RGB"), width="stretch")
        st.markdown('<div class="rl-photo-caption">Foto asli yang dianalisis · RiceLens</div></div>', unsafe_allow_html=True)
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
        st.caption("Pemeriksaan awal warna membantu menolak gambar yang jelas bukan tanaman. Namun model klasifikasi tetap dilatih khusus pada kategori daun padi; ia belum dapat memastikan spesies tanaman lain. Jika foto merupakan daun tanaman selain padi, hasil penyakit padi tidak boleh dianggap benar.")
        st.markdown(f'<div class="notice">{DISCLAIMER}</div>', unsafe_allow_html=True)
        st.write("")
        offer_pdf(img, probs, cs)

    st.markdown("---")
    st.subheader(f"Tentang: {info['nama']}")
    render_disease(name, expanded_refs=False)
    if name in ("brown_spot", "narrow_brown_spot", "leaf_blast"):
        st.info("Kategori ini termasuk yang sering tertukar oleh model pada pengujian "
                "(lihat menu Perbandingan Model). Bandingkan ciri pada tabel di menu Informasi Penyakit.")



def looks_like_vegetation(image_pil):
    """Penyaring konservatif berbasis warna untuk menolak foto yang jelas bukan tanaman.
    Ini bukan pengenal spesies dan tidak membuktikan bahwa objek adalah daun padi.
    """
    arr = np.asarray(ImageOps.exif_transpose(image_pil).convert("RGB").resize((180, 180)))
    hsv = np.asarray(Image.fromarray(arr).convert("HSV"))
    hue, sat, val = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    vegetation = ((hue >= 18) & (hue <= 105) & (sat >= 38) & (val >= 35))
    return float(vegetation.mean())

def page_identifikasi():
    st.markdown('<div class="rl-kicker">Analisis citra</div>', unsafe_allow_html=True)
    st.title("Rice leaf health analysis" if st.session_state.get("rl_language", "ID") == "EN" else "Analisis kesehatan daun padi")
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

    st.markdown('<div class="rl-kicker">Pilih cara mengambil gambar</div>', unsafe_allow_html=True)
    tab_up, tab_cam = st.tabs(["Upload photo", "Take a photo"] if st.session_state.get("rl_language", "ID") == "EN" else ["Unggah foto", "Ambil foto dengan kamera"])
    img = None
    with tab_up:
        st.markdown("### Choose a leaf photo to analyze" if st.session_state.get("rl_language", "ID") == "EN" else "### Pilih foto daun yang ingin diperiksa")
        st.caption("Use a focused photo with good lighting, taken from a suitable distance." if st.session_state.get("rl_language", "ID") == "EN" else "Gunakan foto yang fokus, tidak terlalu jauh, dan memiliki pencahayaan yang cukup.")
        f = st.file_uploader("Pilih atau seret foto ke area ini", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        if f is not None:
            try:
                img = open_image(f)
            except Exception:
                st.error("File tidak dapat dibaca sebagai gambar. Coba file lain.")
    with tab_cam:
        st.markdown("### Center the leaf in your camera" if st.session_state.get("rl_language", "ID") == "EN" else "### Posisikan daun di tengah kamera")
        st.caption("Press the capture button below the camera preview. Phone cameras require HTTPS or localhost." if st.session_state.get("rl_language", "ID") == "EN" else "Tekan tombol ambil foto di bawah pratinjau kamera. Kamera ponsel memerlukan HTTPS atau localhost.")
        shot = st.camera_input("Ambil foto daun sekarang", label_visibility="visible")
        if shot is not None:
            try:
                img = open_image(shot)
            except Exception:
                st.error("Foto dari kamera tidak dapat dibaca.")

    if img is None:
        st.markdown('<div class="notice">Tips: foto satu daun dengan cahaya cukup, fokus pada '
                    'bagian yang bergejala, latar sederhana.</div>', unsafe_allow_html=True)
        return

    vegetation_score = looks_like_vegetation(img)
    if vegetation_score < 0.055:
        st.error("Gambar ini tidak menunjukkan ciri visual tanaman/daun yang cukup. RiceLens menghentikan prediksi agar tidak memberikan diagnosis penyakit padi yang keliru. Silakan unggah foto daun dengan pencahayaan cukup.")
        return
    with st.spinner("Memeriksa gambar dan menganalisis daun..."):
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
    st.markdown('<div class="rl-kicker">Pusat pengetahuan</div>', unsafe_allow_html=True)
    st.title("Pusat informasi penyakit padi")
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
    st.markdown('<div class="rl-kicker">Evaluasi performa</div>', unsafe_allow_html=True)
    st.title("Evaluasi kecerdasan model")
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
    st.markdown('<div class="rl-kicker">Tentang RiceLens</div>', unsafe_allow_html=True)
    st.title("Mengenal teknologi RiceLens")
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


{"Dashboard": page_dashboard, "Identifikasi Penyakit": page_identifikasi,
 "Informasi Penyakit": page_info, "Perbandingan Model": page_compare,
 "Tentang Aplikasi": page_about}[page]()
