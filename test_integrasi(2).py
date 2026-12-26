"""
test_integrasi.py - RiceLens (Tahap 7)

Menjalankan: python test_integrasi.py
(dari folder RiceLens, venv aktif)

Yang diuji:
  A. File yang dibutuhkan aplikasi ada.
  B. Jalur prediksi APLIKASI (PIL -> preprocess_for_predict -> model) pada data uji
     memberi akurasi yang sama dengan hasil evaluasi di notebook 05
     (membuktikan tidak ada beda antara pipeline evaluasi dan aplikasi).
  C. Kasus tepi: gambar grayscale, PNG transparan, mode P, sangat kecil, sangat besar,
     gambar bukan daun, dan file rusak.
  D. Semua halaman aplikasi terbuka tanpa error (Streamlit AppTest).
Semua angka dihitung dari proses nyata dan disimpan ke results/integration_test.json.
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from preprocessing import preprocess_for_predict, rgb_to_model_input  # noqa: E402

report = {"A_file": {}, "B_akurasi_jalur_aplikasi": {}, "C_kasus_tepi": [], "D_halaman": {}}


def judul(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


# ----------------------------------------------------------------------------
judul("A. Cek file yang dibutuhkan")
perlu = ["app.py", "disease_info.py", "preprocessing.py", "class_names.json",
         "dataset_split.csv", "results/summary.json",
         "models/model_rgb.keras", "models/model_hsv.keras", "assets/logo.png"]
for f in perlu:
    ada = (ROOT / f).exists()
    report["A_file"][f] = ada
    print(("  OK   " if ada else "  HILANG  ") + f)
if not all(report["A_file"].values()):
    print("\nAda file yang hilang. Lengkapi dulu, lalu jalankan ulang.")

import tensorflow as tf  # noqa: E402

class_names = json.loads((ROOT / "class_names.json").read_text(encoding="utf-8"))
summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
models = {cs: tf.keras.models.load_model(ROOT / f"models/model_{cs}.keras", compile=False)
          for cs in ("rgb", "hsv") if (ROOT / f"models/model_{cs}.keras").exists()}
for cs, m in models.items():
    n_out = m.output_shape[-1]
    ok = n_out == len(class_names)
    print(f"  Model {cs.upper()}: output {n_out} kelas, cocok dengan class_names.json: {ok}")
    report["A_file"][f"jumlah_kelas_model_{cs}_cocok"] = bool(ok)

# ----------------------------------------------------------------------------
judul("B. Akurasi jalur aplikasi pada data uji (harus sama dengan notebook 05)")
df = pd.read_csv(ROOT / "dataset_split.csv")
test = df[df["split"] == "test"].reset_index(drop=True)
paths = [ROOT / "dataset" / p if not (ROOT / p).exists() else ROOT / p for p in test["rel_path"]]
missing = [str(p) for p in paths if not p.exists()]
if missing:
    print(f"  {len(missing)} gambar uji tidak ditemukan, contoh: {missing[0]}")
    print("  Bagian B dilewati. Cek lokasi folder dataset terhadap kolom rel_path di dataset_split.csv.")
    report["B_akurasi_jalur_aplikasi"]["dilewati"] = f"{len(missing)} gambar tidak ditemukan"
else:
    y = test["label"].to_numpy()
    t0 = time.time()
    rgb_small = []
    for p in paths:  # jalur aplikasi: buka dengan PIL lalu preprocess_for_predict
        img = Image.open(p)
        img.load()
        rgb_small.append(img)
    for cs, m in models.items():
        X = np.concatenate([preprocess_for_predict(im, cs) for im in rgb_small], axis=0)
        pred = m.predict(X, batch_size=64, verbose=0).argmax(1)
        acc = float((pred == y).mean())
        acc_nb = summary["test_metrics"][cs]["accuracy"]
        print(f"  {cs.upper()}: akurasi jalur aplikasi = {acc:.4f} | akurasi notebook 05 = {acc_nb:.4f} "
              f"| selisih = {acc - acc_nb:+.4f}")
        report["B_akurasi_jalur_aplikasi"][cs] = {
            "n": int(len(y)), "akurasi_aplikasi": acc, "akurasi_notebook05": float(acc_nb),
            "selisih": acc - float(acc_nb)}
    print(f"  (waktu total: {time.time() - t0:.0f} dtk untuk {len(y)} gambar x {len(models)} model)")
    del rgb_small

# ----------------------------------------------------------------------------
judul("C. Kasus tepi (aplikasi tidak boleh crash, probabilitas harus valid)")
rng = np.random.default_rng(0)


def bikin_kasus():
    rgb = (rng.random((300, 300, 3)) * 255).astype(np.uint8)
    yield "grayscale (mode L)", Image.fromarray(rgb[..., 0], "L")
    yield "PNG transparan (RGBA)", Image.fromarray(np.dstack([rgb, np.full((300, 300), 128, np.uint8)]), "RGBA")
    yield "palet (mode P)", Image.fromarray(rgb).convert("P")
    yield "sangat kecil 16x16", Image.fromarray(rgb[:16, :16])
    yield "sangat besar 4000x3000", Image.fromarray((rng.random((3000, 4000, 3)) * 255).astype(np.uint8))
    yield "bukan daun: putih polos", Image.fromarray(np.full((300, 300, 3), 255, np.uint8))
    yield "bukan daun: hitam polos", Image.fromarray(np.zeros((300, 300, 3), np.uint8))
    yield "bukan daun: noise acak", Image.fromarray(rgb)


for nama, im in bikin_kasus():
    for cs, m in models.items():
        t0 = time.time()
        try:
            p = m.predict(preprocess_for_predict(im, cs), verbose=0)[0]
            valid = bool(np.isfinite(p).all() and abs(p.sum() - 1) < 1e-3)
            top = int(p.argmax())
            hasil = {"kasus": nama, "model": cs, "valid": valid, "prediksi": class_names[top],
                     "keyakinan": float(p[top]), "detik": round(time.time() - t0, 3)}
        except Exception as e:
            hasil = {"kasus": nama, "model": cs, "valid": False, "error": repr(e)}
        report["C_kasus_tepi"].append(hasil)
        status = "OK " if hasil["valid"] else "GAGAL"
        extra = (f"-> {hasil['prediksi']} ({hasil['keyakinan']:.2%})" if "prediksi" in hasil
                 else hasil.get("error"))
        print(f"  {status} [{cs.upper()}] {nama:28s} {extra}")

# file rusak: harus ditolak PIL (aplikasi menangkapnya dan menampilkan pesan)
try:
    Image.open(io.BytesIO(b"ini bukan gambar")).load()
    print("  GAGAL file rusak: seharusnya ditolak, tapi terbaca")
    report["C_kasus_tepi"].append({"kasus": "file rusak", "ditolak": False})
except Exception:
    print("  OK   file rusak ditolak oleh PIL (aplikasi menampilkan pesan 'File tidak dapat dibaca')")
    report["C_kasus_tepi"].append({"kasus": "file rusak", "ditolak": True})

print("\n  Catatan: prediksi pada gambar bukan daun tetap memilih salah satu kelas. Model tidak punya")
print("  kelas 'bukan daun'. Ini keterbatasan yang dicatat; lihat keyakinan untuk kewaspadaan.")

# ----------------------------------------------------------------------------
judul("D. Semua halaman aplikasi terbuka tanpa error")
try:
    from streamlit.testing.v1 import AppTest
    halaman = ["Dashboard", "Identifikasi Penyakit", "Informasi Penyakit",
               "Perbandingan Model", "Tentang Aplikasi"]
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    for h in halaman:
        at.sidebar.radio[0].set_value(h).run()
        err = [str(e.value) for e in at.exception]
        report["D_halaman"][h] = "OK" if not err else err
        print(("  OK    " if not err else "  ERROR ") + h + ("" if not err else f"  {err[0][:150]}"))
except Exception as e:
    print("  AppTest tidak bisa dijalankan:", repr(e)[:200])
    report["D_halaman"]["catatan"] = repr(e)[:200]

# ----------------------------------------------------------------------------
out = ROOT / "results" / "integration_test.json"
out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nSelesai. Hasil lengkap disimpan di {out}")
print("Kirim ke aku: seluruh teks output di terminal ini.")
