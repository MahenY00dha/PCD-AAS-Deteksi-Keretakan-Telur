"""features.py - ciri bentuk (rasio retakan dst.), tekstur GLCM dan LBP, penggabungan vektor fitur."""
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

KOLOM_KOMPONEN = ["Komponen", "Area_px", "Perimeter", "Panjang", "Circularity", "Aspect_ratio",
                  "Centroid_x", "Centroid_y", "x", "y", "w", "h"]
FITUR_TEPI_TERSEDIA = ("rasio_retak", "jumlah_komponen", "panjang_terpanjang", "circularity", "luas_retak")
PROPERTI_GLCM = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")


# ---------------------------------------------------------------- bentuk
def ekstraksi_bentuk(citra_biner, luas_telur, area_minimum=200):
    """Buang komponen kecil lalu hitung fitur bentuk. Return (bersih, tabel_komponen, ringkas)."""
    if area_minimum < 0:
        raise ValueError("area_minimum tidak boleh negatif.")
    n, lab, stats, cent = cv2.connectedComponentsWithStats(citra_biner, connectivity=8)
    bersih = np.zeros_like(citra_biner)
    baris = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < area_minimum:
            continue
        bersih[lab == i] = 255
        komp = (lab == i).astype(np.uint8) * 255
        kont, _ = cv2.findContours(komp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        utama = max(kont, key=lambda c: cv2.arcLength(c, True))
        per = cv2.arcLength(utama, True)
        luas_k = cv2.contourArea(utama)
        x, y, w, h = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                      int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
        baris.append({"Area_px": area, "Perimeter": per, "Panjang": per / 2.0,
                      "Circularity": 4 * np.pi * luas_k / per ** 2 if per > 0 else 0.0,
                      "Aspect_ratio": max(w, h) / max(min(w, h), 1),
                      "Centroid_x": float(cent[i][0]), "Centroid_y": float(cent[i][1]), "x": x, "y": y, "w": w, "h": h})
    tabel = pd.DataFrame(baris, columns=KOLOM_KOMPONEN[1:])
    tabel.insert(0, "Komponen", range(1, len(tabel) + 1))
    luas_retak = int(np.count_nonzero(bersih))
    if len(tabel):
        utama = tabel.loc[tabel["Perimeter"].idxmax()]
        panjang, circ = float(utama["Panjang"]), float(utama["Circularity"])
    else:
        panjang, circ = 0.0, 0.0
    ringkas = {"luas_retak": luas_retak,
               "rasio_retak": 100.0 * luas_retak / luas_telur if luas_telur > 0 else 0.0,
               "jumlah_komponen": int(len(tabel)), "panjang_terpanjang": panjang, "circularity": circ}
    return bersih, tabel, ringkas


# ---------------------------------------------------------------- tekstur
def hitung_glcm(gray, mask, glcm_level=16, glcm_jarak=(1,), glcm_sudut=(0, 45, 90, 135)):
    """GLCM ternormalisasi (level x level x jarak x sudut) hanya dari piksel di dalam mask."""
    if not (2 <= glcm_level <= 64):
        raise ValueError("glcm_level harus 2-64.")
    if any(d < 1 for d in glcm_jarak):
        raise ValueError("glcm_jarak harus >= 1.")
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("Mask kosong, tekstur tidak bisa dihitung.")
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    g, m = gray[y0:y1, x0:x1], mask[y0:y1, x0:x1] > 0
    q = (g.astype(np.float32) / 256.0 * glcm_level).astype(np.uint8) + 1      # 1..level; 0 = di luar telur
    q[~m] = 0
    P = graycomatrix(q, distances=list(glcm_jarak), angles=np.deg2rad(list(glcm_sudut)),
                     levels=glcm_level + 1, symmetric=True, normed=False)
    P = P[1:, 1:, :, :].astype(np.float64)
    return P / np.maximum(P.sum(axis=(0, 1), keepdims=True), 1.0)


def hitung_lbp(gray, mask, lbp_titik=8, lbp_radius=1):
    """Return (peta_lbp_uint8, histogram_ternormalisasi) di dalam mask."""
    if lbp_titik < 4 or lbp_radius < 1:
        raise ValueError("lbp_titik minimal 4 dan lbp_radius minimal 1.")
    lbp = local_binary_pattern(gray, lbp_titik, lbp_radius, method="uniform")
    nilai = lbp[mask > 0].astype(int)
    if nilai.size == 0:
        raise ValueError("Mask kosong, LBP tidak bisa dihitung.")
    hist = np.bincount(nilai, minlength=lbp_titik + 2) / nilai.size
    return np.where(mask > 0, lbp, 0).astype(np.uint8), hist


def ekstraksi_tekstur(gray, mask, glcm_level=16, glcm_jarak=(1,), glcm_sudut=(0, 45, 90, 135),
                      lbp_titik=8, lbp_radius=1, pakai_glcm=True, pakai_lbp=True):
    """Return (fitur_glcm, fitur_lbp, peta_lbp). Dict kosong untuk cabang yang tidak dipakai."""
    f_glcm, f_lbp, peta = {}, {}, None
    if pakai_glcm:
        P = hitung_glcm(gray, mask, glcm_level, glcm_jarak, glcm_sudut)
        for prop in PROPERTI_GLCM:
            nilai = graycoprops(P, prop)
            for i, d in enumerate(glcm_jarak):
                f_glcm[f"glcm_{prop}_d{d}"] = float(np.nan_to_num(nilai[i].mean()))
    if pakai_lbp:
        peta, hist = hitung_lbp(gray, mask, lbp_titik, lbp_radius)
        f_lbp = {f"lbp_{i}": float(h) for i, h in enumerate(hist)}
    return f_glcm, f_lbp, peta


# ---------------------------------------------------------------- gabung
def gabung_fitur(f_tepi, f_glcm, f_lbp, fitur_dipakai=("tepi", "glcm", "lbp"),
                 fitur_tepi=("rasio_retak", "jumlah_komponen", "panjang_terpanjang")):
    """Gabungkan fitur menjadi satu vektor (Series float). Nama berawalan tepi_, glcm_, lbp_."""
    dipakai = set(fitur_dipakai)
    if not dipakai or not dipakai <= {"tepi", "glcm", "lbp"}:
        raise ValueError("fitur_dipakai harus subset tak kosong dari {'tepi','glcm','lbp'}.")
    v = {}
    if "tepi" in dipakai:
        for n in fitur_tepi:
            if n not in FITUR_TEPI_TERSEDIA or n not in f_tepi:
                raise ValueError(f"Fitur tepi '{n}' tidak tersedia.")
            v[f"tepi_{n}"] = float(f_tepi[n])
    if "glcm" in dipakai:
        if not f_glcm:
            raise ValueError("Fitur GLCM diminta tetapi belum dihitung.")
        v.update(f_glcm)
    if "lbp" in dipakai:
        if not f_lbp:
            raise ValueError("Fitur LBP diminta tetapi belum dihitung.")
        v.update(f_lbp)
    return pd.Series(np.nan_to_num(np.array(list(v.values()), dtype=float)), index=list(v.keys()))


def kolom_untuk(nama_kolom, fitur_dipakai):
    """Pilih kolom dari vektor fitur penuh sesuai kelompok yang dipakai (urutan asli dipertahankan)."""
    awalan = tuple(f"{g}_" for g in fitur_dipakai)
    return [c for c in nama_kolom if c.startswith(awalan)]
