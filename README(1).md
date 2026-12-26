# RiceLens

Sistem identifikasi penyakit daun padi berbasis pengolahan citra digital.

**Judul penelitian:** Analisis Pengaruh Ruang Warna RGB dan HSV terhadap Kinerja Convolutional Neural Network (CNN) untuk Klasifikasi Penyakit Daun Padi.

## Menjalankan secara lokal

```powershell
python -m venv venv
.\\venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi dibuka melalui browser pada alamat lokal yang ditampilkan Streamlit. Pengguna tidak perlu memasang aplikasi di perangkat ketika RiceLens sudah di-deploy ke layanan hosting web.

## Deploy agar dapat diakses melalui browser

1. Unggah folder project ke repository GitHub.
2. Buka Streamlit Community Cloud dan hubungkan repository.
3. Pilih `app.py` sebagai Main file path.
4. Deploy. Setelah proses selesai, gunakan URL web yang diberikan untuk membuka RiceLens di laptop atau ponsel.

Model `models/model_rgb.keras` dan `models/model_hsv.keras` harus tetap ada agar fitur prediksi berfungsi. Dataset gambar mentah tidak disertakan dalam paket ringan.

## Isi project

- `app.py` — aplikasi Streamlit, halaman pembuka, pengenalan, dashboard, identifikasi, informasi, evaluasi, dan tentang.
- `assets/` — logo bundar RiceLens, wordmark, dan foto cover sawah.
- `models/` — model CNN RGB dan HSV untuk prediksi.
- `preprocessing.py` — preprocessing prediksi.
- `disease_info.py` — informasi kategori penyakit dan hama.
- `results/` — ringkasan metrik dan grafik evaluasi.
- `notebooks/` — notebook eksplorasi, preprocessing, pelatihan, dan evaluasi (output notebook dibersihkan agar ukuran lebih ringan).

## Catatan

Hasil RiceLens adalah prediksi awal berbasis model CNN, bukan pengganti diagnosis ahli pertanian. Untuk memastikan jenis penyakit dan penanganannya, konsultasikan dengan penyuluh pertanian atau ahli perlindungan tanaman.
