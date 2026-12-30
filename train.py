"""train.py - jalankan eksperimen, pilih konfigurasi terbaik, simpan model dan ambang.

Contoh:
    python train.py --data "/path/ke/dataset"          # dataset berisi folder normal/ dan retak/
    python train.py --data dataset --cepat             # hanya K1-K3, SVM linear C=1, segmentasi default

Alur: split holdout (tidak dipakai memilih konfigurasi) -> ekstraksi fitur -> CV berulang tiap kandidat
-> pilih terbaik -> pilih ambang dari prediksi out-of-fold -> nilai SEKALI pada holdout -> latih ulang dengan semua data -> simpan.
"""
import argparse
import json
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import classify as cl
import config as cfg
from features import kolom_untuk
from pipeline import jalankan
from preprocess import load_image

FITUR_PENUH = ("tepi", "glcm", "lbp")


def kumpulkan_berkas(data_dir):
    """Daftar (path, label) dari data_dir/<kelas>/*. Urutan deterministik."""
    berkas = []
    for k in cfg.KELAS:
        folder = data_dir / k
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder tidak ditemukan: {folder} (diharapkan {data_dir}/normal dan {data_dir}/retak)")
        berkas += [(p, k) for p in sorted(folder.iterdir()) if p.suffix.lower() in cfg.EKSTENSI]
    if not berkas:
        raise FileNotFoundError(f"Tidak ada citra di {data_dir}")
    return berkas


def ekstrak_dataset(berkas, param_dasar, log=print):
    """Vektor fitur penuh (tepi+glcm+lbp) untuk semua berkas. Citra yang gagal dilewati dan dicatat."""
    baris, index, gagal = [], [], []
    t0 = time.perf_counter()
    for i, (path, _) in enumerate(berkas, 1):
        try:
            hasil = jalankan(load_image(path), **{**param_dasar, "fitur_dipakai": FITUR_PENUH})
            baris.append(hasil["vektor_fitur"]); index.append(str(path))
        except Exception as e:                                   # satu foto buruk tidak boleh menghentikan pelatihan
            gagal.append((str(path), str(e)))
        if i % 20 == 0 or i == len(berkas):
            log(f"    {i}/{len(berkas)} citra ({time.perf_counter() - t0:.0f} dtk)")
    return pd.DataFrame(baris, index=index), gagal


def ukur_waktu(berkas, param, n=8):
    """Median waktu pipeline (detik/citra) untuk konfigurasi tertentu pada n citra pertama (setelah 1x warm-up)."""
    citra = [load_image(p) for p, _ in berkas[:n]]
    jalankan(citra[0], **param)
    return float(np.median([jalankan(c, **param)["waktu_komputasi"] for c in citra]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=lambda s: __import__("pathlib").Path(s), default=cfg.DATASET_DIR)
    ap.add_argument("--out", type=lambda s: __import__("pathlib").Path(s), default=cfg.MODEL_PATH)
    ap.add_argument("--cepat", action="store_true", help="hanya K1-K3 dengan SVM linear C=1")
    ap.add_argument("--beta", type=float, default=cfg.BETA_AMBANG, help="bobot recall untuk memilih ambang (F-beta)")
    ap.add_argument("--tanpa-latih-ulang", action="store_true",
                    help="simpan model yang dilatih dari data latih saja (tanpa holdout ikut dilatih)")
    a = ap.parse_args()

    berkas = kumpulkan_berkas(a.data)
    y_all = np.array([k for _, k in berkas])
    print(f"Dataset: {len(berkas)} citra | " + ", ".join(f"{k}={int((y_all == k).sum())}" for k in cfg.KELAS))

    segmentasi_kand = ("gray_otsu",) if a.cepat else cfg.KANDIDAT_SEGMENTASI
    svm_kand = ({"svm_kernel": "linear", "svm_C": 1.0},) if a.cepat else cfg.KANDIDAT_SVM

    # 1. Ekstraksi fitur (sekali per varian segmentasi; K1-K3 hanyalah subset kolom). Tidak memakai label.
    fitur, gagal_semua = {}, []
    for seg in segmentasi_kand:
        print(f"Ekstraksi fitur (segmentasi={seg}) ...")
        df, gagal = ekstrak_dataset(berkas, cfg.buat_param(metode_segmentasi=seg))
        fitur[seg] = df; gagal_semua += gagal
    if gagal_semua:
        print(f"{len(gagal_semua)} citra gagal diproses (dilewati):")
        for p, e in gagal_semua[:10]:
            print("   -", p, "->", e)
    ok = set.intersection(*[set(df.index) for df in fitur.values()])
    berkas = [(p, k) for p, k in berkas if str(p) in ok]
    y_all = np.array([k for _, k in berkas])
    nama = [str(p) for p, _ in berkas]
    for seg in fitur:
        fitur[seg] = fitur[seg].loc[nama]

    # 2. Holdout: tidak dipakai untuk memilih konfigurasi apa pun
    i_tr, i_te = train_test_split(np.arange(len(berkas)), test_size=cfg.RASIO_UJI, stratify=y_all, random_state=cfg.RANDOM_STATE)
    i_tr, i_te = sorted(i_tr), sorted(i_te)
    print(f"Split: {len(i_tr)} data latih (dipakai CV) + {len(i_te)} holdout")

    # 3. CV berulang untuk tiap kandidat (hanya pada data latih)
    kandidat = []
    for seg, (kode, grup), svm in product(segmentasi_kand, cfg.KANDIDAT_FITUR.items(), svm_kand):
        kolom = kolom_untuk(fitur[seg].columns, grup)
        X = fitur[seg][kolom].values[i_tr]
        oof, met = cl.cv_oof(X, y_all[i_tr], **svm)
        r = cl.ringkas_metrik(met)
        kandidat.append({"konfigurasi": kode, "segmentasi": seg, "fitur": "+".join(grup), "jumlah_fitur": len(kolom),
                         "svm_kernel": svm["svm_kernel"], "svm_C": svm["svm_C"],
                         "f1": r["f1"][0], "f1_std": r["f1"][1], "akurasi": r["akurasi"][0],
                         "precision": r["precision"][0], "recall": r["recall"][0], "_oof": oof.mean(axis=0), "_kolom": kolom})
    tabel = pd.DataFrame(kandidat).sort_values(["f1", "akurasi", "jumlah_fitur"], ascending=[False, False, True]).reset_index(drop=True)
    terbaik = tabel.iloc[0]
    cetak = tabel.drop(columns=["_oof", "_kolom"]).round(3)
    print("\nHasil cross-validation pada data latih (urut dari terbaik):")
    print(cetak.head(10).to_string())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cetak.to_csv(a.out.parent / "cv_hasil.csv", index=False)

    # 4. Baseline ambang tunggal (pembanding)
    rasio = fitur[terbaik["segmentasi"]]["tepi_rasio_retak"].values
    base = cl.ringkas_metrik(cl.cv_baseline_rasio(rasio[i_tr], y_all[i_tr]))
    print(f"\nBaseline ambang tunggal rasio retakan (CV): F1 = {base['f1'][0]:.3f}, akurasi = {base['akurasi'][0]:.3f}")
    print(f"Terbaik SVM: {terbaik['konfigurasi']} {terbaik['segmentasi']} {terbaik['svm_kernel']} C={terbaik['svm_C']}: "
          f"F1 = {terbaik['f1']:.3f} (+/- {terbaik['f1_std']:.3f})")

    # 5. Ambang dari prediksi out-of-fold, lalu nilai SEKALI pada holdout
    kolom = terbaik["_kolom"]
    svm = {"svm_kernel": terbaik["svm_kernel"], "svm_C": float(terbaik["svm_C"])}
    ambang = cl.pilih_ambang(y_all[i_tr], terbaik["_oof"], a.beta)
    X_all = fitur[terbaik["segmentasi"]][kolom].values
    model_tr = cl.latih(X_all[i_tr], y_all[i_tr], **svm)
    pred = cl.ke_label(cl.proba_retak(model_tr, X_all[i_te]), ambang)
    m_uji = cl.hitung_metrik(y_all[i_te], pred)
    print(f"\nHoldout ({len(i_te)} citra, ambang = {ambang:.3f}): akurasi = {m_uji['akurasi']:.3f}, precision = {m_uji['precision']:.3f}, "
          f"recall = {m_uji['recall']:.3f}, F1 = {m_uji['f1']:.3f}  [TP={m_uji['TP']} FP={m_uji['FP']} FN={m_uji['FN']} TN={m_uji['TN']}]")
    salah = [nama[i] for i, p in zip(i_te, pred) if p != y_all[i]]
    if salah:
        print("Salah pada:", *salah, sep="\n   - ")

    # 6. Model akhir
    param_akhir = cfg.buat_param(metode_segmentasi=terbaik["segmentasi"], fitur_dipakai=tuple(cfg.KANDIDAT_FITUR[terbaik["konfigurasi"]]))
    idx_final = i_tr if a.tanpa_latih_ulang else list(range(len(y_all)))
    model_final = cl.latih(X_all[idx_final], y_all[idx_final], **svm)
    waktu = ukur_waktu(berkas, param_akhir)
    metrik = {"konfigurasi": terbaik["konfigurasi"], "fitur": terbaik["fitur"], "jumlah_citra": len(y_all),
              "cv_data_latih": {k: terbaik[k] for k in ("f1", "f1_std", "akurasi", "precision", "recall")},
              "baseline_ambang_tunggal_cv": {k: v[0] for k, v in base.items()},
              "holdout": {**m_uji, "jumlah": len(i_te), "salah": salah}, "svm": svm,
              "waktu_ekstraksi_detik": waktu, "dilatih_dengan_semua_data": not a.tanpa_latih_ulang, "beta": a.beta}
    cl.simpan_bundle(a.out, model_final, param_akhir, kolom, ambang, metrik, svm=svm)
    with open(a.out.parent / "laporan.json", "w") as f:
        json.dump(metrik, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nModel disimpan ke {a.out}  (waktu ekstraksi ~{waktu * 1000:.0f} ms/citra)")
    print("Catatan: angka kinerja yang dilaporkan adalah CV data latih dan holdout; model akhir dilatih ulang dengan seluruh data"
          if not a.tanpa_latih_ulang else "Model akhir dilatih dari data latih saja.")


if __name__ == "__main__":
    main()
