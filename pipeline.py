"""pipeline.py - merangkai semua tahap menjadi satu alur dua cabang (tepi dan tekstur) -> vektor fitur."""
import time

import cv2
import numpy as np
import pandas as pd

from config import buat_param
from preprocess import segmentasi, erosi_mask, preprocessing
from detection import deteksi_tepi, morfologi
from features import KOLOM_KOMPONEN, ekstraksi_bentuk, ekstraksi_tekstur, gabung_fitur


def buat_overlay(citra_bgr, bersih, mask=None):
    """Retakan merah, kontur telur hijau. Return citra BGR."""
    ov = citra_bgr.copy()
    ov[bersih > 0] = (0, 0, 255)
    if mask is not None:
        kont, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, kont, -1, (0, 255, 0), max(1, min(ov.shape[:2]) // 400))
    return ov


def jalankan(citra, **override):
    """Pipeline dua cabang. Parameter lewat keyword (lihat config.PARAM_DEFAULT).

    Return dict berisi output antara, vektor_fitur (pd.Series), dan waktu_tahap/waktu_komputasi (detik).
    Cabang yang tidak ada di `fitur_dipakai` dilewati.
    """
    p = buat_param(**override)
    pakai = set(p["fitur_dipakai"])
    if not pakai or not pakai <= {"tepi", "glcm", "lbp"}:
        raise ValueError("fitur_dipakai harus subset tak kosong dari {'tepi','glcm','lbp'}.")
    waktu = {}
    t_awal = time.perf_counter()

    t = time.perf_counter()
    mask, luas = segmentasi(citra, p["metode_segmentasi"], p["ukuran_blur_segmentasi"], p["kernel_closing_segmentasi"])
    mask_dalam = erosi_mask(mask, luas, p["erode_ratio"])
    waktu["segmentasi"] = time.perf_counter() - t
    if luas <= 0 or not mask_dalam.any():
        raise ValueError("Telur tidak terdeteksi pada citra ini.")

    t = time.perf_counter()
    gray, filt, enh = preprocessing(citra, p["jenis_filter"], p["kernel_filter"], p["clahe_clip"], p["clahe_tile"],
                                    p["bilateral_d"], p["bilateral_sigma"])
    waktu["preprocessing"] = time.perf_counter() - t

    tepi = hasil_morf = bersih = np.zeros(gray.shape, np.uint8)
    tabel, f_tepi = pd.DataFrame(columns=KOLOM_KOMPONEN), {}
    if "tepi" in pakai:
        t = time.perf_counter()
        tepi, _ = deteksi_tepi(enh, mask_dalam, p["detektor"], p["k_sigma"], p["canny_k_tinggi"], p["canny_rasio_rendah"])
        waktu["deteksi_tepi"] = time.perf_counter() - t
        t = time.perf_counter()
        hasil_morf = morfologi(tepi, p["operasi_morfologi"], p["kernel_morfologi"], p["bentuk_kernel"], p["iterasi"])
        waktu["morfologi"] = time.perf_counter() - t
        t = time.perf_counter()
        bersih, tabel, f_tepi = ekstraksi_bentuk(hasil_morf, luas, p["area_minimum"])
        waktu["fitur_bentuk"] = time.perf_counter() - t

    f_glcm, f_lbp, peta_lbp = {}, {}, None
    if "glcm" in pakai or "lbp" in pakai:
        t = time.perf_counter()
        f_glcm, f_lbp, peta_lbp = ekstraksi_tekstur(enh, mask_dalam, p["glcm_level"], p["glcm_jarak"], p["glcm_sudut"],
                                                    p["lbp_titik"], p["lbp_radius"], "glcm" in pakai, "lbp" in pakai)
        waktu["tekstur"] = time.perf_counter() - t

    t = time.perf_counter()
    vektor = gabung_fitur(f_tepi, f_glcm, f_lbp, p["fitur_dipakai"], p["fitur_tepi"])
    waktu["gabung_fitur"] = time.perf_counter() - t
    total = time.perf_counter() - t_awal

    return {"mask": mask, "mask_dalam": mask_dalam, "luas_telur": luas, "gray": gray, "enhanced": enh,
            "tepi": tepi, "morfologi": hasil_morf, "bersih": bersih, "tabel_komponen": tabel,
            "fitur_tepi": f_tepi, "peta_lbp": peta_lbp, "vektor_fitur": vektor,
            "waktu_tahap": waktu, "waktu_komputasi": total}
