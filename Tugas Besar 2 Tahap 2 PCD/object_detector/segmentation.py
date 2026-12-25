"""Langkah 3-5: peta beda dari latar, thresholding, morfologi, pemisahan objek.

Bayangan hanya menggelapkan latar, warnanya tetap warna latar. Karena itu objek
dicari dari BEDA WARNA, bukan dari gelap-terang.
"""

import cv2
import numpy as np

SATURASI_LATAR_BERWARNA = 80   # di atas ini latar dianggap berwarna (mis. karton merah)
BATAS_GELAP = 0.40             # latar netral: harus > 40% lebih gelap agar bukan bayangan tipis
AMBANG_MIN, AMBANG_MAKS = 30, 60   # pengaman untuk ambang Otsu
KERNEL_OPENING = 3
KERNEL_CLOSING = 5
LUAS_MINIMUM = 0.001          # 0.05% luas foto; lebih kecil dianggap noise


def peta_beda(H, S, V, latar):
    """Citra keabuan: makin terang, makin berbeda dari latar."""
    H_latar, S_latar, V_latar = latar
    if np.median(S_latar) > SATURASI_LATAR_BERWARNA:
        # Latar berwarna: objek putih/abu/hitam punya saturasi jauh lebih rendah.
        # Bayangan justru saturasinya sama atau naik, sehingga tidak ikut.
        beda_s = S_latar - S
        # Objek berwarna lain dikenali dari beda hue.
        beda_h = abs(H - H_latar)
        beda_h = 2 * np.minimum(beda_h, 180 - beda_h)
        beda_h[(S < 60) | (V < 0.45 * V_latar)] = 0   # hue tidak andal bila pucat/gelap
        beda = np.maximum(beda_s, beda_h)
    else:
        # Latar netral (HVS): objek berwarna saturasinya naik, objek hitam sangat gelap.
        gelap = 1 - V / np.maximum(V_latar, 1)
        beda = np.maximum(S - S_latar, (gelap - BATAS_GELAP) * 255)
    return np.clip(beda, 0, 255).astype(np.uint8)


def binarisasi(beda):
    """Ambang otomatis Otsu, dihitung untuk setiap foto."""
    otsu, _ = cv2.threshold(beda, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ambang = min(max(otsu, AMBANG_MIN), AMBANG_MAKS)
    _, biner = cv2.threshold(beda, ambang, 255, cv2.THRESH_BINARY)
    return biner, ambang


def morfologi(biner):
    """Opening membuang bintik, closing menambal celah kecil (tulisan, pantulan)."""
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (KERNEL_OPENING,) * 2)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL_CLOSING,) * 2)
    biner = cv2.morphologyEx(biner, cv2.MORPH_OPEN, k_open)
    return cv2.morphologyEx(biner, cv2.MORPH_CLOSE, k_close)


def cari_objek(biner):
    """Mengembalikan daftar (kontur_luar, daftar_kontur_lubang).

    RETR_CCOMP dipakai agar lubang di dalam objek ikut tercatat.
    Objek yang menyentuh tepi foto diabaikan karena bentuknya terpotong.
    """
    t, l = biner.shape
    kontur, hierarki = cv2.findContours(biner, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    objek = []
    for i, k in enumerate(kontur):
        adalah_lubang = hierarki[0][i][3] >= 0
        if adalah_lubang or cv2.contourArea(k) < LUAS_MINIMUM * t * l:
            continue
        x, y, w, h = cv2.boundingRect(k)
        if x <= 1 or y <= 1 or x + w >= l - 1 or y + h >= t - 1:
            continue
        lubang = [kontur[j] for j in range(len(kontur)) if hierarki[0][j][3] == i]
        objek.append((k, lubang))
    objek.sort(key=lambda o: cv2.boundingRect(o[0])[:2][::-1])
    return objek
