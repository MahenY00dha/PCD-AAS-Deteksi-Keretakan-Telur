"""app.py - antarmuka Gradio: unggah foto telur -> Normal / Retak.

Jalankan:  python app.py            (lokal, http://127.0.0.1:7860)
           python app.py --share    (tautan publik sementara, berguna di Colab)
Model dibaca dari models/model.joblib (hasil train.py).
"""
import argparse

import cv2
import gradio as gr
import numpy as np
import pandas as pd

import classify as cl
import config as cfg
from pipeline import buat_overlay, jalankan
from preprocess import dari_rgb, periksa_segmentasi

try:
    BUNDLE = cl.muat_bundle(cfg.MODEL_PATH)
    PESAN_MODEL = None
except FileNotFoundError as e:
    BUNDLE, PESAN_MODEL = None, str(e)


def _rgb(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB)


def prediksi(gambar, ambang):
    """Dipanggil Gradio. Return (label_dict, ringkasan_md, overlay, galeri, tabel_fitur)."""
    if BUNDLE is None:
        raise gr.Error(PESAN_MODEL)
    if gambar is None:
        raise gr.Error("Unggah foto telur terlebih dahulu.")
    try:
        citra = dari_rgb(gambar)
        hasil = jalankan(citra, **BUNDLE["param"])
    except ValueError as e:
        raise gr.Error(f"Foto tidak dapat diproses: {e}")
    vektor = hasil["vektor_fitur"]
    label, p = cl.prediksi_bundle(BUNDLE, vektor, ambang)
    peringatan = periksa_segmentasi(hasil["mask"], hasil["luas_telur"])

    overlay = _rgb(buat_overlay(citra, hasil["bersih"], hasil["mask"]))
    galeri = [(_rgb(hasil["mask"]), "Mask telur"), (_rgb(hasil["enhanced"]), "Filter + CLAHE"),
              (_rgb(hasil["morfologi"]), "Tepi + morfologi")]
    if hasil["peta_lbp"] is not None:
        pl = cv2.normalize(hasil["peta_lbp"], None, 0, 255, cv2.NORM_MINMAX)
        galeri.append((_rgb(cv2.applyColorMap(pl, cv2.COLORMAP_TURBO)), "Peta LBP"))

    ft = hasil["fitur_tepi"]
    tabel = pd.DataFrame({"Ukuran": ["Rasio area retakan (%)", "Jumlah komponen retakan", "Retakan terpanjang (px)",
                                     "Probabilitas retak", "Ambang keputusan", "Waktu proses (ms)"],
                          "Nilai": [f"{ft.get('rasio_retak', 0):.3f}", f"{ft.get('jumlah_komponen', 0)}",
                                    f"{ft.get('panjang_terpanjang', 0):.1f}", f"{p:.3f}", f"{ambang:.2f}",
                                    f"{hasil['waktu_komputasi'] * 1000:.0f}"]})
    ikon = "🔴 **RETAK**" if label == cfg.POSITIF else "🟢 **NORMAL**"
    md = f"## {ikon}\nProbabilitas retak: **{p:.1%}** (ambang {ambang:.2f})"
    if peringatan:
        md += "\n\n⚠️ " + "\n\n⚠️ ".join(peringatan)
    return {cfg.KELAS[1]: p, cfg.KELAS[0]: 1 - p}, md, overlay, galeri, tabel


def buat_antarmuka():
    with gr.Blocks(title="Deteksi Keretakan Telur") as demo:
        gr.Markdown("# 🥚 Deteksi Keretakan Cangkang Telur\nUnggah satu foto telur (latar polos, satu telur per foto). "
                    "Retakan yang terdeteksi ditandai **merah**.")
        if BUNDLE is None:
            gr.Markdown(f"⚠️ **Model belum tersedia.** {PESAN_MODEL}")
        else:
            m = BUNDLE["metrik"]
            gr.Markdown(f"Model: konfigurasi **{m['konfigurasi']}** ({m['fitur']}), dilatih {BUNDLE['dibuat']}. "
                        f"Akurasi holdout: **{m['holdout']['akurasi']:.0%}** pada {m['holdout']['jumlah']} citra "
                        f"(perkiraan kasar; data uji kecil).")
        with gr.Row():
            with gr.Column():
                masukan = gr.Image(type="numpy", label="Foto telur", image_mode="RGB")
                ambang = gr.Slider(0.05, 0.95, value=BUNDLE["ambang"] if BUNDLE else 0.5, step=0.01,
                                   label="Ambang probabilitas retak (turunkan agar lebih sensitif terhadap retakan)")
                tombol = gr.Button("Periksa", variant="primary")
            with gr.Column():
                label = gr.Label(label="Hasil", num_top_classes=2)
                ringkasan = gr.Markdown()
                overlay = gr.Image(label="Retakan terdeteksi (merah)", interactive=False)
        galeri = gr.Gallery(label="Tahapan pemrosesan", columns=4, height=220)
        tabel = gr.Dataframe(label="Ukuran dan waktu", interactive=False)
        keluaran = [label, ringkasan, overlay, galeri, tabel]
        tombol.click(prediksi, [masukan, ambang], keluaran)
        contoh = sorted(p for p in cfg.CONTOH_DIR.glob("*") if p.suffix.lower() in cfg.EKSTENSI) if cfg.CONTOH_DIR.is_dir() else []
        if contoh:
            gr.Examples([[str(p), ambang.value] for p in contoh[:6]], inputs=[masukan, ambang])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="buat tautan publik sementara")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    buat_antarmuka().launch(share=a.share, server_name="127.0.0.1", server_port=a.port, inbrowser=True)
