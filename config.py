"""config.py - parameter dan path terpusat.

Semua nilai yang bisa diubah ada di sini. Path dapat ditimpa lewat environment variable
(DATASET_DIR, MODEL_DIR, MODEL_PATH) tanpa mengubah kode.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path(os.environ.get("DATASET_DIR", BASE_DIR / "dataset"))   # berisi normal/ dan retak/
MODEL_DIR = Path(os.environ.get("MODEL_DIR", BASE_DIR / "models"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", MODEL_DIR / "model.joblib"))
CONTOH_DIR = BASE_DIR / "contoh"                                           # foto contoh untuk antarmuka (opsional)

KELAS = ("normal", "retak")
POSITIF = "retak"                                   # kelas positif untuk Precision/Recall/F1
EKSTENSI = (".jpg", ".jpeg", ".png", ".bmp")
UKURAN_MAX = 1280                                   # sisi terpanjang (px); citra lebih besar diperkecil, lebih kecil tidak diubah

RANDOM_STATE = 42
RASIO_UJI = 0.2                                     # porsi data uji (holdout) yang tidak dipakai memilih konfigurasi
CV_FOLDS = 5
CV_ULANG = 3                                        # pengulangan stratified k-fold dengan seed berbeda

FITUR_GRUP = ("tepi", "glcm", "lbp")

# Seluruh parameter pipeline. Nilai di sini adalah default; konfigurasi hanya menimpa yang berbeda.
PARAM_DEFAULT = dict(
    # segmentasi
    metode_segmentasi="gray_otsu",        # 'gray_otsu' | 'saturasi_otsu'
    ukuran_blur_segmentasi=7,
    kernel_closing_segmentasi=15,
    erode_ratio=0.06,
    # preprocessing + CLAHE
    jenis_filter="gaussian",              # 'gaussian' | 'median' | 'bilateral' | 'none'
    kernel_filter=3,
    clahe_clip=2.0,                       # 0 = tanpa CLAHE
    clahe_tile=8,
    bilateral_d=9,
    bilateral_sigma=50,
    # cabang 1: deteksi tepi + morfologi
    detektor="sobel",                     # 'sobel' | 'prewitt' | 'canny'
    k_sigma=3.0,
    canny_k_tinggi=4.0,
    canny_rasio_rendah=0.5,
    operasi_morfologi="closing",
    kernel_morfologi=3,
    bentuk_kernel="rectangle",
    iterasi=1,
    area_minimum=200,                     # piksel pada resolusi kerja <= UKURAN_MAX
    fitur_tepi=("rasio_retak", "jumlah_komponen", "panjang_terpanjang"),
    # cabang 2: tekstur
    glcm_level=16,
    glcm_jarak=(1,),
    glcm_sudut=(0, 45, 90, 135),
    lbp_titik=8,
    lbp_radius=1,
    # kombinasi fitur yang dihitung
    fitur_dipakai=("tepi", "glcm", "lbp"),
)

# Kandidat yang dibandingkan oleh train.py (semua dinilai dengan cross-validation)
KANDIDAT_SEGMENTASI = ("gray_otsu", "saturasi_otsu")
KANDIDAT_FITUR = {"K1": ("tepi",), "K2": ("tepi", "glcm"), "K3": ("tepi", "glcm", "lbp")}
KANDIDAT_SVM = (
    {"svm_kernel": "linear", "svm_C": 0.1},
    {"svm_kernel": "linear", "svm_C": 1.0},
    {"svm_kernel": "linear", "svm_C": 10.0},
    {"svm_kernel": "rbf", "svm_C": 1.0},
    {"svm_kernel": "rbf", "svm_C": 10.0},
)
BETA_AMBANG = 1.0     # bobot recall untuk memilih ambang probabilitas (F-beta). 1.0 = F1; 2.0 = lebih mementingkan recall retak

# Batas pemeriksaan kualitas citra di antarmuka
LUAS_TELUR_MIN = 0.03    # fraksi luas citra
LUAS_TELUR_MAX = 0.90


def buat_param(**override):
    """Gabungkan PARAM_DEFAULT dengan override; tolak nama parameter yang tidak dikenal."""
    tak_dikenal = set(override) - set(PARAM_DEFAULT)
    if tak_dikenal:
        raise TypeError(f"Parameter tidak dikenal: {sorted(tak_dikenal)}")
    return {**PARAM_DEFAULT, **override}
