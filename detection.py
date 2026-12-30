"""detection.py - deteksi tepi (Sobel/Prewitt/Canny) dan morfologi."""
import cv2
import numpy as np

KERNEL_SOBEL = (np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64),
                np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64))
KERNEL_PREWITT = (np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64),
                  np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float64))


def hitung_gradien(gray, jenis="sobel"):
    """Magnitudo gradien |Gx| + |Gy| (float64)."""
    kx, ky = KERNEL_PREWITT if jenis == "prewitt" else KERNEL_SOBEL
    f = gray.astype(np.float64)
    return np.abs(cv2.filter2D(f, cv2.CV_64F, kx)) + np.abs(cv2.filter2D(f, cv2.CV_64F, ky))


def deteksi_tepi(citra_enh, mask_dalam, metode="sobel", k_sigma=3.0, canny_k_tinggi=4.0, canny_rasio_rendah=0.5):
    """Return (biner_uint8, dict_ambang). Hanya piksel di dalam mask_dalam yang dianalisis."""
    if metode not in ("sobel", "prewitt", "canny"):
        raise ValueError("Metode deteksi tepi tidak tersedia.")
    area = mask_dalam > 0
    peta = hitung_gradien(citra_enh, "prewitt" if metode == "prewitt" else "sobel")
    nilai = peta[area]
    if nilai.size == 0:
        return np.zeros(citra_enh.shape, np.uint8), {}
    if metode == "canny":
        tinggi = nilai.mean() + canny_k_tinggi * nilai.std()
        rendah = canny_rasio_rendah * tinggi
        e = cv2.Canny(citra_enh, rendah, tinggi)
        return cv2.bitwise_and(e, e, mask=mask_dalam), {"ambang_tinggi": float(tinggi), "ambang_rendah": float(rendah)}
    thr = nilai.mean() + k_sigma * nilai.std()
    return ((peta > thr) & area).astype(np.uint8) * 255, {"ambang": float(thr)}


def morfologi(citra_biner, operasi="closing", ukuran_kernel=3, bentuk_kernel="rectangle", iterasi=1):
    if ukuran_kernel < 1 or ukuran_kernel % 2 == 0:
        raise ValueError("Ukuran kernel harus ganjil.")
    if iterasi < 1:
        raise ValueError("Iterasi minimal 1.")
    bentuk = {"rectangle": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    jenis = {"opening": cv2.MORPH_OPEN, "closing": cv2.MORPH_CLOSE, "erosion": cv2.MORPH_ERODE, "dilation": cv2.MORPH_DILATE}
    if bentuk_kernel not in bentuk:
        raise ValueError("Bentuk kernel tidak tersedia.")
    if operasi == "none":
        return citra_biner.copy()
    if operasi not in jenis:
        raise ValueError("Operasi tidak tersedia.")
    kernel = cv2.getStructuringElement(bentuk[bentuk_kernel], (ukuran_kernel, ukuran_kernel))
    return cv2.morphologyEx(citra_biner, jenis[operasi], kernel, iterations=iterasi)
