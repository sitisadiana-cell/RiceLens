"""
preprocessing.py - RiceLens
Satu-satunya tempat preprocessing didefinisikan. File ini dipakai oleh
notebook training DAN aplikasi Streamlit, sehingga preprocessing saat
prediksi sama persis dengan saat training.

Ruang warna yang didukung: "rgb" dan "hsv".

Catatan HSV (OpenCV, uint8): H = 0-179, S = 0-255, V = 0-255.
Normalisasi: H / 179, S / 255, V / 255  -> semua channel berada di [0, 1].
"""

import numpy as np
import cv2
from PIL import Image

IMG_SIZE = (128, 128)          # (lebar, tinggi); boleh diubah, tapi samakan RGB & HSV
VALID_SPACES = ("rgb", "hsv")


def to_rgb_array(image) -> np.ndarray:
    """Terima path (str), PIL.Image, atau ndarray RGB -> ndarray uint8 (H, W, 3) RGB."""
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    image = np.asarray(image)
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    return image


def resize_rgb(rgb: np.ndarray, size=IMG_SIZE) -> np.ndarray:
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def rgb_to_model_input(rgb_uint8: np.ndarray, color_space: str) -> np.ndarray:
    """RGB uint8 yang sudah di-resize -> float32 [0,1] sesuai ruang warna."""
    if color_space not in VALID_SPACES:
        raise ValueError(f"color_space harus salah satu dari {VALID_SPACES}")

    if color_space == "rgb":
        return rgb_uint8.astype(np.float32) / 255.0

    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 0] /= 179.0
    hsv[..., 1] /= 255.0
    hsv[..., 2] /= 255.0
    return hsv


def preprocess_image(image, color_space: str, size=IMG_SIZE) -> np.ndarray:
    """Pipeline lengkap (dipakai di training dan prediksi).
    Return: ndarray float32 shape (H, W, 3)."""
    rgb = resize_rgb(to_rgb_array(image), size)
    return rgb_to_model_input(rgb, color_space)


def preprocess_for_predict(image, color_space: str, size=IMG_SIZE) -> np.ndarray:
    """Sama seperti preprocess_image + dimensi batch -> (1, H, W, 3)."""
    return np.expand_dims(preprocess_image(image, color_space, size), axis=0)


def augment_rgb(rgb_uint8: np.ndarray, rng=None) -> np.ndarray:
    """Augmentasi HANYA untuk data training, dilakukan pada citra RGB uint8
    SEBELUM konversi ke HSV.

    Alasan: kalau augmentasi (rotasi, brightness, dsb.) dilakukan langsung pada
    channel HSV, nilai Hue bisa keluar rentang / salah makna (Hue bersifat
    melingkar). Dengan augmentasi di RGB lalu konversi, nilai HSV selalu valid
    dan perlakuan augmentasi untuk RGB & HSV identik.
    """
    rng = rng or np.random.default_rng()
    out = rgb_uint8.copy()

    if rng.random() < 0.5:                      # flip horizontal
        out = out[:, ::-1]
    if rng.random() < 0.5:                      # flip vertikal
        out = out[::-1, :]

    k = int(rng.integers(0, 4))                 # rotasi kelipatan 90 derajat
    out = np.rot90(out, k)

    factor = rng.uniform(0.85, 1.15)            # brightness ringan
    out = np.clip(out.astype(np.float32) * factor, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(out)


if __name__ == "__main__":
    # Uji cepat dengan gambar acak (bukan data asli)
    dummy = np.random.randint(0, 256, (200, 300, 3), dtype=np.uint8)
    for cs in VALID_SPACES:
        x = preprocess_image(dummy, cs)
        print(cs, x.shape, x.dtype, "min=%.3f max=%.3f" % (x.min(), x.max()))
