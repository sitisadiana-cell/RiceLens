"""
data_pipeline.py - RiceLens
Membaca dataset_split.csv, men-cache gambar yang sudah di-resize, dan membuat
tf.data.Dataset untuk RGB maupun HSV. Dipakai di notebook training (Colab/VS Code).

Prinsip:
- Split TIDAK dibuat ulang di sini; selalu dibaca dari dataset_split.csv
  (supaya RGB dan HSV memakai pembagian data yang sama persis).
- Augmentasi hanya untuk split "train", dilakukan pada RGB uint8 lalu baru
  dikonversi ke ruang warna target (lihat preprocessing.augment_rgb).
- Seed yang sama => urutan data dan nilai augmentasi sama untuk RGB dan HSV.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import (IMG_SIZE, to_rgb_array, resize_rgb,
                           rgb_to_model_input, augment_rgb)

SPLITS = ("train", "val", "test")


def load_split_csv(root):
    root = Path(root)
    df = pd.read_csv(root / "dataset_split.csv")
    with open(root / "class_names.json", encoding="utf-8") as f:
        class_names = json.load(f)
    return df, class_names


def get_split_arrays(root, size=IMG_SIZE, use_cache=True):
    """Return dict: {'train': (x_uint8, y), 'val': (...), 'test': (...)}.
    x_uint8 berbentuk (N, tinggi, lebar, 3) RGB, sudah di-resize.
    Hasil disimpan ke cache_<W>x<H>.npz agar run berikutnya cepat."""
    root = Path(root)
    df, _ = load_split_csv(root)
    cache = root / f"cache_{size[0]}x{size[1]}.npz"

    if use_cache and cache.exists():
        z = np.load(cache)
        # cache hanya dipakai kalau urutan file sama dengan CSV saat ini
        if z["n_rows"] == len(df) and (z["paths_hash"] == hash_paths(df)):
            return {s: (z[f"x_{s}"], z[f"y_{s}"]) for s in SPLITS}

    out, store = {}, {}
    for s in SPLITS:
        sub = df[df["split"] == s]
        x = np.zeros((len(sub), size[1], size[0], 3), np.uint8)
        for i, rel in enumerate(sub["rel_path"]):
            x[i] = resize_rgb(to_rgb_array(str(root / rel)), size)
        y = sub["label"].to_numpy().astype(np.int32)
        out[s] = (x, y)
        store[f"x_{s}"], store[f"y_{s}"] = x, y
        print(f"{s}: {x.shape}")
    if use_cache:
        np.savez(cache, n_rows=len(df), paths_hash=hash_paths(df), **store)
    return out


def hash_paths(df):
    import hashlib
    return hashlib.md5("|".join(df["rel_path"]).encode()).hexdigest()


def make_dataset(x_uint8, y, color_space, batch_size=32, augment=False, seed=42):
    """Buat tf.data.Dataset (batch, H, W, 3) float32 di rentang [0, 1]."""
    import tensorflow as tf

    n, h, w, _ = x_uint8.shape
    rng = np.random.default_rng(seed)

    def gen():
        idx = rng.permutation(n) if augment else np.arange(n)
        for i in idx:
            img = augment_rgb(x_uint8[i], rng) if augment else x_uint8[i]
            yield rgb_to_model_input(img, color_space), y[i]

    ds = tf.data.Dataset.from_generator(
        gen,
        output_signature=(tf.TensorSpec((h, w, 3), tf.float32),
                          tf.TensorSpec((), tf.int32)),
    )
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
