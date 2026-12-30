"""Uji tambahan untuk Bagian 4.2 laporan. Taruh di folder deteksi_telur lalu jalankan: python uji_tambahan.py"""
import collections
import hashlib

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

import classify as cl
import config as cfg
import train as tr
from features import kolom_untuk
from pipeline import jalankan
from preprocess import load_image, periksa_segmentasi

berkas = tr.kumpulkan_berkas(cfg.DATASET_DIR)
y = np.array([k for _, k in berkas])

# 1) Kontrol latar: hanya statistik warna HSV pita tepi foto (8%), telur tidak dilihat
X = []
for p, _ in berkas:
    img = load_image(p)
    h, w = img.shape[:2]
    b = int(0.08 * min(h, w))
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pita = np.concatenate([hsv[:b].reshape(-1, 3), hsv[-b:].reshape(-1, 3),
                           hsv[:, :b].reshape(-1, 3), hsv[:, -b:].reshape(-1, 3)])
    X.append(np.r_[pita.mean(0), pita.std(0)])
for kernel in ("linear", "rbf"):
    _, m = cl.cv_oof(np.array(X), y, svm_kernel=kernel, svm_C=1.0)
    print("Latar saja", kernel, {k: round(v[0], 3) for k, v in cl.ringkas_metrik(m).items()})

# 2) Peringatan segmentasi per kelas
hitung = collections.Counter()
for p, k in berkas:
    h = jalankan(load_image(p))
    hitung[k] += bool(periksa_segmentasi(h["mask"], h["luas_telur"]))
print("Citra dengan peringatan segmentasi:", dict(hitung))

# 3) Tanpa duplikat: buang file identik dan salinan beda ukuran (normal 7 = normal 1)
sudah, bersih = set(), []
for p, k in berkas:
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    if md5 in sudah or p.name == "telur normal 7.jpg":
        continue
    sudah.add(md5)
    bersih.append((p, k))
y2 = np.array([k for _, k in bersih])
F, _ = tr.ekstrak_dataset(bersih, cfg.buat_param(), log=lambda s: None)
kolom = kolom_untuk(F.columns, cfg.KANDIDAT_FITUR["K2"])
X2 = F[kolom].values
i_tr, i_te = train_test_split(np.arange(len(y2)), test_size=cfg.RASIO_UJI, stratify=y2,
                              random_state=cfg.RANDOM_STATE)
i_tr, i_te = sorted(i_tr), sorted(i_te)
oof, m = cl.cv_oof(X2[i_tr], y2[i_tr], svm_kernel="linear", svm_C=10.0)
ambang = cl.pilih_ambang(y2[i_tr], oof.mean(axis=0))
model = cl.latih(X2[i_tr], y2[i_tr], svm_kernel="linear", svm_C=10.0)
uji = cl.hitung_metrik(y2[i_te], cl.ke_label(cl.proba_retak(model, X2[i_te]), ambang))
print("Tanpa duplikat:", len(y2), "citra; CV", {k: round(v[0], 3) for k, v in cl.ringkas_metrik(m).items()})
print("Holdout", {k: round(v, 3) for k, v in uji.items()})
