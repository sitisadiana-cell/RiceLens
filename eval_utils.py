"""
eval_utils.py - RiceLens
Fungsi evaluasi (tanpa TensorFlow) untuk 05_evaluation_comparison.ipynb.
Semua angka dihitung dari prediksi model pada data yang benar-benar ada.
"""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             classification_report, confusion_matrix)


def compute_metrics(y_true, y_pred):
    out = {"accuracy": accuracy_score(y_true, y_pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, average=avg, zero_division=0)
        out[f"precision_{avg}"], out[f"recall_{avg}"], out[f"f1_{avg}"] = p, r, f
    return out


def per_class_report(y_true, y_pred, class_names):
    labels = list(range(len(class_names)))
    rep = classification_report(y_true, y_pred, labels=labels,
                                target_names=class_names, output_dict=True,
                                zero_division=0)
    return pd.DataFrame(rep).T


def confusion(y_true, y_pred, num_classes):
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def top_confusions(cm, class_names, k=5):
    """k kesalahan terbanyak (kelas asli -> diprediksi sebagai)."""
    rows = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                rows.append((class_names[i], class_names[j], int(cm[i, j])))
    rows.sort(key=lambda r: -r[2])
    return pd.DataFrame(rows[:k], columns=["kelas_asli", "diprediksi_sebagai", "jumlah"])


def mcnemar_exact(y_true, pred_a, pred_b):
    """Uji McNemar eksak (dua sisi) untuk dua model pada data uji yang sama.
    b = A benar & B salah; c = A salah & B benar."""
    ok_a = np.asarray(pred_a) == np.asarray(y_true)
    ok_b = np.asarray(pred_b) == np.asarray(y_true)
    b = int(np.sum(ok_a & ~ok_b))
    c = int(np.sum(~ok_a & ok_b))
    p = 1.0 if (b + c) == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"A_benar_B_salah": b, "A_salah_B_benar": c, "p_value": p}


def group_bootstrap_diff(y_true, pred_a, pred_b, groups, n_boot=2000, seed=0):
    """Selisih akurasi (A - B) dengan interval kepercayaan 95% memakai bootstrap
    per KELOMPOK (gambar yang sangat mirip diambil sebagai satu unit), supaya
    ketidakpastian tidak diremehkan oleh gambar-gambar yang berkerabat."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    g = pd.Series(np.asarray(groups))
    df = pd.DataFrame({"g": g,
                       "a": (pred_a == y_true).astype(int),
                       "b": (pred_b == y_true).astype(int)})
    agg = df.groupby("g").agg(n=("a", "size"), a=("a", "sum"), b=("b", "sum"))
    n, a, b = agg["n"].to_numpy(), agg["a"].to_numpy(), agg["b"].to_numpy()
    rng = np.random.default_rng(seed)
    k = len(agg)
    diffs = np.empty(n_boot)
    for t in range(n_boot):
        idx = rng.integers(0, k, k)
        tot = n[idx].sum()
        diffs[t] = (a[idx].sum() - b[idx].sum()) / tot
    point = (a.sum() - b.sum()) / n.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff_accuracy_A_minus_B": float(point), "ci95_low": float(lo),
            "ci95_high": float(hi), "n_groups": int(k)}
