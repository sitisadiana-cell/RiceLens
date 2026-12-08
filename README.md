# RiceLens

Sistem identifikasi penyakit daun padi berbasis pengolahan citra digital (Tugas Besar PCD).

**Judul penelitian:** Analisis Pengaruh Ruang Warna RGB dan HSV terhadap Kinerja Convolutional Neural Network (CNN) untuk Klasifikasi Penyakit Daun Padi.

> Hasil RiceLens adalah prediksi awal, bukan pengganti diagnosis ahli pertanian.

## Struktur

```
RiceLens/
├── dataset/          # taruh dataset hasil unduhan di sini (tidak ikut git)
├── notebooks/        # 01-05, dibuat bertahap
├── models/           # model_rgb.keras, model_hsv.keras (dari Colab)
├── assets/           # logo.png
├── app.py            # aplikasi Streamlit
├── preprocessing.py  # preprocessing bersama (training = prediksi)
├── disease_info.py   # info penyakit (diisi setelah dataset diperiksa)
├── cek_env.py        # uji instalasi library
└── requirements.txt
```

## Setup (Windows, PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python cek_env.py
python preprocessing.py
```

## Menjalankan aplikasi

```powershell
streamlit run app.py
```

## Status tahap

- [x] Tahap 1: lingkungan dan kerangka proyek
- [ ] Tahap 2: unduh dan periksa dataset
- [ ] Tahap 3: notebook preprocessing RGB/HSV
- [ ] Tahap 4: training CNN RGB dan HSV
- [ ] Tahap 5: evaluasi dan perbandingan
- [ ] Tahap 6-7: aplikasi Streamlit dan integrasi
- [ ] Tahap 8: dokumentasi untuk artikel ilmiah
