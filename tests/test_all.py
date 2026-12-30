import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import classify as cl
import config as cfg
import detection as dt
import features as ft
import preprocess as pp
from dummy import buat_citra
from pipeline import jalankan


@pytest.fixture(scope="module")
def citra_retak():
    return buat_citra(True, 1)


@pytest.fixture(scope="module")
def citra_normal():
    return buat_citra(False, 2)


def test_resize_tidak_membesarkan_dan_memperkecil():
    kecil, besar = np.zeros((100, 200, 3), np.uint8), np.zeros((3000, 2000, 3), np.uint8)
    assert pp.resize_max(kecil).shape == kecil.shape
    assert max(pp.resize_max(besar).shape[:2]) == cfg.UKURAN_MAX


def test_dari_rgb_menerima_gray_dan_rgba():
    assert pp.dari_rgb(np.zeros((50, 60), np.uint8)).shape == (50, 60, 3)
    assert pp.dari_rgb(np.zeros((50, 60, 4), np.uint8)).shape == (50, 60, 3)


def test_segmentasi_dan_validasi(citra_retak):
    mask, luas = pp.segmentasi(citra_retak, "saturasi_otsu")
    assert set(np.unique(mask)) <= {0, 255} and 0.05 < luas / mask.size < 0.85
    assert np.count_nonzero(pp.erosi_mask(mask, luas)) < np.count_nonzero(mask)
    for kasus in [dict(metode="xyz"), dict(ukuran_blur=4)]:
        with pytest.raises(ValueError):
            pp.segmentasi(citra_retak, **kasus)


def test_preprocessing_validasi(citra_retak):
    g, f, e = pp.preprocessing(citra_retak)
    assert g.shape == f.shape == e.shape and e.dtype == np.uint8
    with pytest.raises(ValueError):
        pp.preprocessing(citra_retak, "gaussian", 4)


def test_deteksi_tepi_dan_morfologi(citra_retak):
    mask, luas = pp.segmentasi(citra_retak)
    md = pp.erosi_mask(mask, luas)
    _, _, enh = pp.preprocessing(citra_retak)
    for m in ("sobel", "prewitt", "canny"):
        biner, _ = dt.deteksi_tepi(enh, md, m)
        assert np.count_nonzero(biner[md == 0]) == 0
    assert np.array_equal(dt.morfologi(biner, "none"), biner)
    with pytest.raises(ValueError):
        dt.morfologi(biner, "closing", 4)


def test_fitur_tekstur(citra_retak):
    mask, luas = pp.segmentasi(citra_retak)
    md = pp.erosi_mask(mask, luas)
    _, _, enh = pp.preprocessing(citra_retak)
    P = ft.hitung_glcm(enh, md)
    assert P.shape == (16, 16, 1, 4) and np.allclose(P.sum(axis=(0, 1)), 1)
    peta, hist = ft.hitung_lbp(enh, md)
    assert len(hist) == 10 and np.isclose(hist.sum(), 1)
    with pytest.raises(ValueError):
        ft.hitung_lbp(enh, np.zeros_like(md))


def test_pipeline_jumlah_fitur_dan_cabang_dilewati(citra_retak):
    n = {g: len(jalankan(citra_retak, fitur_dipakai=g)["vektor_fitur"]) for g in [("tepi",), ("tepi", "glcm"), ("tepi", "glcm", "lbp")]}
    assert list(n.values()) == [3, 8, 18]
    assert "tekstur" not in jalankan(citra_retak, fitur_dipakai=("tepi",))["waktu_tahap"]
    with pytest.raises(TypeError):
        jalankan(citra_retak, parameter_salah=1)
    with pytest.raises(ValueError):
        jalankan(citra_retak, fitur_dipakai=("warna",))
    with pytest.raises(ValueError):
        jalankan(np.full((200, 200, 3), 128, np.uint8))        # tidak ada telur


def test_retak_punya_rasio_lebih_besar(citra_retak, citra_normal):
    r = jalankan(citra_retak)["fitur_tepi"]["rasio_retak"]
    n = jalankan(citra_normal)["fitur_tepi"]["rasio_retak"]
    assert r > n


def test_svm_skala_dan_ambang():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(4, 1, (20, 3))])
    y = np.array(["normal"] * 20 + ["retak"] * 20)
    oof, met = cl.cv_oof(X, y, ulang=2)
    assert met[0]["akurasi"] > 0.9
    oof2, _ = cl.cv_oof(X * np.array([1, 1000, 1]), y, ulang=2)
    assert np.allclose(oof, oof2, atol=1e-6)                      # StandardScaler membuat hasil tak bergantung skala
    t = cl.pilih_ambang(y, oof.mean(axis=0))
    assert 0 < t < 1
    with pytest.raises(ValueError):
        cl.latih(X[:20], y[:20])


def test_train_dan_inferensi(tmp_path):
    from dummy import buat_dataset
    import subprocess
    buat_dataset(tmp_path / "data", n_normal=14, n_retak=14)
    out = tmp_path / "m" / "model.joblib"
    r = subprocess.run([sys.executable, str(Path(cfg.BASE_DIR) / "train.py"), "--data", str(tmp_path / "data"), "--out", str(out), "--cepat"],
                       capture_output=True, text=True, cwd=cfg.BASE_DIR)
    assert r.returncode == 0, r.stdout + r.stderr
    b = cl.muat_bundle(out)
    hasil = jalankan(buat_citra(True, 5), **b["param"])
    label, p = cl.prediksi_bundle(b, hasil["vektor_fitur"])
    assert label in cfg.KELAS and 0 <= p <= 1
