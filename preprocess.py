"""preprocess.py - membaca citra, segmentasi telur, filtering + CLAHE."""
import cv2
import numpy as np

from config import UKURAN_MAX, LUAS_TELUR_MIN, LUAS_TELUR_MAX


def resize_max(img, sisi=UKURAN_MAX):
    """Perkecil bila sisi terpanjang > sisi. Citra yang lebih kecil tidak diubah."""
    h, w = img.shape[:2]
    skala = sisi / max(h, w)
    if skala >= 1:
        return img
    return cv2.resize(img, (int(w * skala), int(h * skala)), interpolation=cv2.INTER_AREA)


def load_image(path, ukuran_max=UKURAN_MAX):
    """Baca file citra berwarna (BGR)."""
    data = np.fromfile(str(path), dtype=np.uint8)            # aman untuk path dengan spasi/unicode
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise FileNotFoundError(f"Citra tidak bisa dibaca: {path}")
    return resize_max(img, ukuran_max)


def dari_rgb(array_rgb, ukuran_max=UKURAN_MAX):
    """Array RGB (mis. dari Gradio) -> BGR uint8 ukuran terbatas. Mendukung grayscale dan RGBA."""
    a = np.asarray(array_rgb)
    if a.ndim == 2:
        a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    elif a.shape[2] == 4:
        a = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
    else:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return resize_max(a, ukuran_max)


def segmentasi(citra, metode="gray_otsu", ukuran_blur=7, kernel_closing=15):
    """Return (mask_telur uint8 0/255, luas_piksel). Telur = 255."""
    if ukuran_blur < 3 or ukuran_blur % 2 == 0:
        raise ValueError("ukuran_blur harus ganjil dan minimal 3.")
    if metode == "gray_otsu":
        sumber = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY) if citra.ndim == 3 else citra
    elif metode == "saturasi_otsu":
        if citra.ndim != 3:
            raise ValueError("saturasi_otsu memerlukan citra berwarna.")
        sumber = cv2.cvtColor(citra, cv2.COLOR_BGR2HSV)[:, :, 1]
    else:
        raise ValueError("Metode segmentasi tidak tersedia.")
    blur = cv2.GaussianBlur(sumber, (ukuran_blur, ukuran_blur), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    tepi = np.concatenate([bw[0, :], bw[-1, :], bw[:, 0], bw[:, -1]])
    if tepi.mean() > 127:                                    # telur harus putih, latar hitam
        bw = cv2.bitwise_not(bw)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_closing, kernel_closing))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    kontur, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros(bw.shape, np.uint8)
    if not kontur:
        return mask, 0.0
    terbesar = max(kontur, key=cv2.contourArea)
    cv2.drawContours(mask, [terbesar], -1, 255, -1)
    return mask, float(cv2.contourArea(terbesar))


def erosi_mask(mask, luas_telur, erode_ratio=0.06):
    """Perkecil mask agar tepi luar telur tidak terbaca sebagai retakan."""
    if luas_telur <= 0:
        return mask
    diameter = np.sqrt(4 * luas_telur / np.pi)
    r = max(3, int(erode_ratio * diameter))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(mask, k)


def preprocessing(citra, jenis_filter="gaussian", ukuran_kernel=3, clahe_clip=2.0, clahe_tile=8,
                  bilateral_d=9, bilateral_sigma=50):
    """Return (gray, hasil_filter, hasil_clahe)."""
    if jenis_filter in ("gaussian", "median") and (ukuran_kernel < 3 or ukuran_kernel % 2 == 0):
        raise ValueError("Ukuran kernel harus ganjil dan minimal 3.")
    gray = cv2.cvtColor(citra, cv2.COLOR_BGR2GRAY) if citra.ndim == 3 else citra.copy()
    if jenis_filter == "gaussian":
        filt = cv2.GaussianBlur(gray, (ukuran_kernel, ukuran_kernel), 0)
    elif jenis_filter == "median":
        filt = cv2.medianBlur(gray, ukuran_kernel)
    elif jenis_filter == "bilateral":
        filt = cv2.bilateralFilter(gray, bilateral_d, bilateral_sigma, bilateral_sigma)
    elif jenis_filter == "none":
        filt = gray.copy()
    else:
        raise ValueError("Jenis filter tidak tersedia.")
    if clahe_clip and clahe_clip > 0:
        enh = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile)).apply(filt)
    else:
        enh = filt.copy()
    return gray, filt, enh


def periksa_segmentasi(mask, luas_telur):
    """Daftar peringatan kualitas (kosong = tampak wajar). Dipakai antarmuka agar pengguna tahu bila hasil meragukan."""
    pesan = []
    total = mask.shape[0] * mask.shape[1]
    frac = luas_telur / total if total else 0
    if luas_telur <= 0 or frac < LUAS_TELUR_MIN:
        pesan.append("Telur hampir tidak terdeteksi. Pastikan telur terlihat jelas dengan latar polos.")
    elif frac > LUAS_TELUR_MAX:
        pesan.append("Objek terdeteksi hampir memenuhi seluruh foto. Jauhkan kamera atau pakai latar polos.")
    ys, xs = np.nonzero(mask)
    if ys.size and (ys.min() == 0 or xs.min() == 0 or ys.max() == mask.shape[0] - 1 or xs.max() == mask.shape[1] - 1):
        pesan.append("Telur menyentuh tepi foto; sebagian bisa terpotong sehingga hasil kurang andal.")
    return pesan
