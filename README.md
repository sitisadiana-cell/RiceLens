# RiceLens

## Menjalankan di Windows (PowerShell / VS Code)

1. Ekstrak ZIP ini terlebih dahulu.
2. Buka folder `RiceLens` di VS Code.
3. Buka terminal PowerShell di folder yang sama (folder yang berisi `app.py`).
4. Jalankan perintah berikut satu per satu:

```powershell
& "$env:USERPROFILE\.local\bin\uv.exe" venv --python 3.12 .venv
& "$env:USERPROFILE\.local\bin\uv.exe" pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jika folder `.venv` sudah ada dan berfungsi, lewati perintah pertama. Setelah Streamlit berjalan, buka alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`).

**Penting:** jalankan tepat `app.py`, bukan `app_cover_rapi.py` atau file lain. `app.py` di paket ini sudah memakai tombol Streamlit asli untuk navigasi cover, bukan tautan HTML di dalam iframe.

## Isi
- `app.py`: aplikasi utama RiceLens.
- `models/`: model CNN RGB dan HSV.
- `assets/`: logo dan gambar cover.
- `preprocessing.py`, `disease_info.py`, `report_pdf.py`: modul pendukung.
- `results/`: ringkasan evaluasi.
