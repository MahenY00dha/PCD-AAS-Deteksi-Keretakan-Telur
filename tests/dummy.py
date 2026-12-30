"""Data sintetis HANYA untuk menguji kode (bukan data penelitian)."""
import cv2
import numpy as np


def buat_citra(retak, seed, besar=False):
    rng = np.random.default_rng(seed)
    kondisi = [1.0, 0.78, 0.55][seed % 3]
    h, w = 420, 520
    yy, xx = np.mgrid[0:h, 0:w]
    cx, cy = 260 + int(rng.integers(-25, 25)), 210 + int(rng.integers(-15, 15))
    ax = (int(rng.integers(95, 115)), int(rng.integers(130, 150)))
    bg = np.full((h, w, 3), (232, 230, 228), np.float32)
    bayang = np.zeros((h, w), np.float32)
    cv2.ellipse(bayang, (cx + 28, cy + 22), ax, 0, 0, 360, 1.0, -1)
    bg *= 1 - 0.35 * cv2.GaussianBlur(bayang, (41, 41), 0)[..., None]
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (cx, cy), ax, 0, 0, 360, 255, -1)
    m = m > 0
    warna = np.array([62, 108, 168], np.float32) + rng.normal(0, 6, 3).astype(np.float32)
    shade = 1.1 - 0.35 * (((xx - cx) / ax[0]) * 0.6 + ((yy - cy) / ax[1]) * 0.8 + 1) / 2
    img = bg.copy()
    img[m] = warna[None, :] * shade[m][:, None]
    pori = (rng.random((h, w)) < 0.02) & m
    img[pori] = img[pori] * 1.25
    if retak:
        kontras = rng.uniform(0.5, 1.0)
        layer = np.zeros((h, w), np.uint8)
        p = np.array([cx + rng.integers(-35, 35), cy + rng.integers(-60, 60)])
        for _ in range(int(rng.integers(5, 9))):
            q = p + rng.integers(-22, 22, 2)
            cv2.line(layer, tuple(int(v) for v in p), tuple(int(v) for v in q), 255, 2)
            p = q
        layer = (layer > 0) & m
        img[layer] = img[layer] * (1 - kontras) + np.array([215, 230, 245], np.float32) * kontras
    img = cv2.GaussianBlur(img * kondisi, (3, 3), 0) + rng.normal(0, 3, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.resize(img, (2400, 1940)) if besar else img


def buat_dataset(folder, n_normal=43, n_retak=42):
    for k, n, retak in [("normal", n_normal, False), ("retak", n_retak, True)]:
        (folder / k).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            cv2.imwrite(str(folder / k / f"telur {k} {i + 1}.jpg"), buat_citra(retak, i + (1000 if retak else 0), besar=(i == 0)))
