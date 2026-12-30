"""classify.py - klasifikasi SVM, evaluasi (metrik, cross-validation), pemilihan ambang, simpan/muat model."""
import platform
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import KELAS, POSITIF, CV_FOLDS, CV_ULANG, RANDOM_STATE


# ---------------------------------------------------------------- model
def bangun_svm(svm_kernel="linear", svm_C=1.0, svm_gamma="scale", cv_kalibrasi=3):
    """StandardScaler + SVM dengan probabilitas terkalibrasi (sigmoid/Platt).

    class_weight='balanced' untuk kelas tidak seimbang. CalibratedClassifierCV dipakai (bukan SVC(probability=True),
    yang sudah dinyatakan usang di scikit-learn terbaru)."""
    if svm_kernel not in ("linear", "rbf"):
        raise ValueError("svm_kernel harus 'linear' atau 'rbf'.")
    if svm_C <= 0:
        raise ValueError("svm_C harus > 0.")
    dasar = SVC(kernel=svm_kernel, C=svm_C, gamma=svm_gamma, class_weight="balanced")
    return make_pipeline(StandardScaler(), CalibratedClassifierCV(dasar, method="sigmoid", cv=cv_kalibrasi, ensemble=False))


def latih(X, y, **param_svm):
    y = np.asarray(y)
    terkecil = int(np.bincount(np.unique(y, return_inverse=True)[1]).min())
    if len(set(y)) < 2 or terkecil < 2:
        raise ValueError("Data latih harus memuat kedua kelas dengan minimal 2 citra per kelas.")
    return bangun_svm(cv_kalibrasi=max(2, min(3, terkecil)), **param_svm).fit(np.asarray(X, dtype=float), y)


def proba_retak(model, X):
    """Probabilitas kelas 'retak' untuk tiap baris X."""
    idx = list(model.classes_).index(POSITIF)
    return model.predict_proba(np.asarray(X, dtype=float))[:, idx]


def ke_label(proba, ambang=0.5):
    return np.where(np.asarray(proba) >= ambang, POSITIF, KELAS[0])


# ---------------------------------------------------------------- metrik
def hitung_metrik(y_true, y_pred, positif=POSITIF):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_true == positif) & (y_pred == positif)).sum())
    fp = int(((y_true != positif) & (y_pred == positif)).sum())
    fn = int(((y_true == positif) & (y_pred != positif)).sum())
    tn = int(((y_true != positif) & (y_pred != positif)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"akurasi": (tp + tn) / max(len(y_true), 1), "precision": prec, "recall": rec, "f1": f1,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def f_beta(y_true, y_pred, beta=1.0):
    m = hitung_metrik(y_true, y_pred)
    p, r = m["precision"], m["recall"]
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r) if (p + r) else 0.0


# ---------------------------------------------------------------- cross-validation
def cv_oof(X, y, n_splits=CV_FOLDS, ulang=CV_ULANG, seed=RANDOM_STATE, **param_svm):
    """Stratified k-fold berulang. Return (proba_oof [ulang x n], daftar_metrik per pengulangan @ambang 0.5)."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    n_splits = max(2, min(n_splits, int(min(np.bincount(np.unique(y, return_inverse=True)[1])))))
    oof = np.zeros((ulang, len(y)))
    metrik = []
    for r in range(ulang):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(X, y):
            oof[r, te] = proba_retak(latih(X[tr], y[tr], **param_svm), X[te])
        metrik.append(hitung_metrik(y, ke_label(oof[r], 0.5)))
    return oof, metrik


def ringkas_metrik(daftar):
    """Rata-rata dan simpangan baku tiap metrik dari beberapa pengulangan."""
    df = pd.DataFrame(daftar)
    return {k: (float(df[k].mean()), float(df[k].std(ddof=0))) for k in ("akurasi", "precision", "recall", "f1")}


def pilih_ambang(y, proba, beta=1.0):
    """Ambang probabilitas yang memaksimalkan F-beta pada prediksi out-of-fold. Seri -> terdekat ke 0.5."""
    y = np.asarray(y)
    proba = np.asarray(proba)
    u = np.unique(proba)
    kandidat = np.concatenate([[0.0], (u[:-1] + u[1:]) / 2, [1.0]]) if len(u) > 1 else np.array([0.5])
    skor = np.array([f_beta(y, ke_label(proba, t), beta) for t in kandidat])
    terbaik = kandidat[skor >= skor.max() - 1e-12]
    return float(terbaik[np.argmin(np.abs(terbaik - 0.5))])


def kalibrasi_ambang_rasio(nilai, y):
    """Baseline aturan tunggal (seperti V2): ambang rasio retakan dengan akurasi tertinggi."""
    nilai, y = np.asarray(nilai, float), np.asarray(y)
    u = np.unique(nilai)
    kand = np.concatenate([[u.min() - 1e-6], (u[:-1] + u[1:]) / 2, [u.max() + 1e-6]]) if len(u) > 1 else np.array([u[0] + 1e-6])
    akur = np.array([(np.where(nilai >= t, POSITIF, KELAS[0]) == y).mean() for t in kand])
    terbaik = kand[akur == akur.max()]
    return float(terbaik[np.argmin(np.abs(terbaik - np.median(terbaik)))])


def cv_baseline_rasio(rasio, y, n_splits=CV_FOLDS, ulang=CV_ULANG, seed=RANDOM_STATE):
    """CV untuk baseline ambang tunggal pada rasio retakan (pembanding kejujuran manfaat SVM)."""
    rasio, y = np.asarray(rasio, float), np.asarray(y)
    metrik = []
    for r in range(ulang):
        pred = np.empty(len(y), dtype=object)
        for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r).split(rasio, y):
            t = kalibrasi_ambang_rasio(rasio[tr], y[tr])
            pred[te] = np.where(rasio[te] >= t, POSITIF, KELAS[0])
        metrik.append(hitung_metrik(y, pred))
    return metrik


# ---------------------------------------------------------------- simpan / muat
def simpan_bundle(path, model, param, nama_fitur, ambang, metrik, svm=None, kelas=KELAS):
    """Simpan semua yang dibutuhkan untuk inferensi dalam satu file."""
    bundle = {"model": model, "param": param, "svm": svm or {}, "nama_fitur": list(nama_fitur), "ambang": float(ambang),
              "metrik": metrik, "kelas": list(kelas), "dibuat": datetime.now().isoformat(timespec="seconds"),
              "versi": {"sklearn": sklearn.__version__, "python": platform.python_version()}}
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def muat_bundle(path):
    if not path.exists():
        raise FileNotFoundError(f"Model belum ada di {path}. Jalankan: python train.py --data <folder dataset>")
    bundle = joblib.load(path)
    if bundle["versi"]["sklearn"] != sklearn.__version__:
        print(f"[peringatan] model dilatih dengan scikit-learn {bundle['versi']['sklearn']}, "
              f"saat ini {sklearn.__version__}. Latih ulang bila muncul error.")
    return bundle


def prediksi_bundle(bundle, vektor, ambang=None):
    """Vektor fitur (Series dengan nama kolom) -> (label, proba_retak). Urutan kolom disesuaikan dengan model."""
    kolom = bundle["nama_fitur"]
    hilang = [c for c in kolom if c not in vektor.index]
    if hilang:
        raise ValueError(f"Fitur tidak lengkap: {hilang[:3]}...")
    x = vektor[kolom].values.astype(float).reshape(1, -1)
    p = float(proba_retak(bundle["model"], x)[0])
    t = bundle["ambang"] if ambang is None else ambang
    return str(ke_label(p, t)), p
