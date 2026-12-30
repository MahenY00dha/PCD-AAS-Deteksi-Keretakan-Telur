"""Skenario eksperimen S0-S7 (laporan Bagian 3.3 dan 4.2). Taruh di folder deteksi_telur, jalankan: python skenario.py
Tiap skenario mengubah SATU faktor dari S0. Citra, pembagian lipatan, dan SVM sama. Holdout tidak dipakai."""
import time

import numpy as np
from sklearn.model_selection import train_test_split

import classify as cl
import config as cfg
import train as tr
from pipeline import jalankan
from preprocess import load_image, periksa_segmentasi

SKENARIO = {
    "S0": {},
    "S1": {"kernel_filter": 5},
    "S2": {"k_sigma": 2.0},
    "S3": {"jenis_filter": "median"},
    "S4": {"detektor": "canny"},
    "S5": {"metode_segmentasi": "saturasi_otsu"},
    "S6": {"fitur_dipakai": ("tepi",)},
    "S7": {"fitur_dipakai": ("tepi", "glcm", "lbp")},
}

berkas = tr.kumpulkan_berkas(cfg.DATASET_DIR)
y_semua = np.array([k for _, k in berkas])
i_latih, _ = train_test_split(np.arange(len(berkas)), test_size=cfg.RASIO_UJI, stratify=y_semua,
                              random_state=cfg.RANDOM_STATE)
i_latih = sorted(i_latih)
citra = [load_image(berkas[i][0]) for i in i_latih]
y = y_semua[i_latih]

print("skenario akurasi precision recall f1 f1_std fisher_rasio ms_per_citra peringatan_segmentasi")
for nama, ubah in SKENARIO.items():
    param = {"fitur_dipakai": ("tepi", "glcm"), **ubah}
    waktu = []
    for _ in range(3):
        t = time.perf_counter()
        hasil = [jalankan(c, **param) for c in citra]
        waktu.append((time.perf_counter() - t) / len(citra) * 1000)
    X = np.array([h["vektor_fitur"].values for h in hasil])
    _, m = cl.cv_oof(X, y, svm_kernel="linear", svm_C=10.0)
    r = cl.ringkas_metrik(m)
    rasio = np.array([h["fitur_tepi"]["rasio_retak"] for h in hasil])
    a, b = rasio[y == "retak"], rasio[y == "normal"]
    fisher = (a.mean() - b.mean()) ** 2 / (a.var() + b.var() + 1e-12)
    warn = sum(bool(periksa_segmentasi(h["mask"], h["luas_telur"])) for h in hasil)
    print(nama, *[f"{r[k][0]:.3f}" for k in ("akurasi", "precision", "recall", "f1")], f"{r['f1'][1]:.3f}",
          f"{fisher:.3f}", f"{np.median(waktu):.0f}", f"{warn}/{len(y)}")
