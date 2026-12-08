"""
app.py - RiceLens (Streamlit)

PLACEHOLDER untuk TAHAP 6. Aplikasi lengkap (Dashboard, Identifikasi,
Informasi Penyakit, Perbandingan Model, Tentang) dibuat setelah model dilatih
dan dievaluasi, supaya semua angka yang tampil berasal dari hasil nyata.

Jalankan:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="RiceLens", page_icon="🌾", layout="wide")
st.title("🌾 RiceLens")
st.write("Sistem identifikasi penyakit daun padi berbasis pengolahan citra digital.")
st.info("Aplikasi sedang dalam pengembangan. Model belum tersedia.")
