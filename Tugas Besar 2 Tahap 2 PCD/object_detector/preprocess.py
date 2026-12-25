"""Langkah 1-2: pra-pemrosesan dan perkiraan latar."""

from pathlib import Path

import cv2
import numpy as np

SISI_TERPANJANG = 1000    # semua foto disamakan ukurannya (px)
KERNEL_BLUR = (5, 5)
LEBAR_TEPI = 0.06         # bagian tepi foto yang dianggap latar (6% lebar)


def baca_citra(path):
    """Membaca foto berwarna (BGR). Aman untuk path Windows berspasi."""
    citra = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if citra is None:
        raise ValueError(f"Gagal membaca {Path(path).name}. Gunakan .png, .jpg, atau .jpeg.")
    return citra


def samakan_ukuran(citra):
    skala = SISI_TERPANJANG / max(citra.shape[:2])
    metode = cv2.INTER_AREA if skala < 1 else cv2.INTER_LINEAR
    return cv2.resize(citra, None, fx=skala, fy=skala, interpolation=metode)


def ke_hsv(citra):
    """Gaussian blur, lalu ubah ke HSV. Mengembalikan H, S, V bertipe float."""
    halus = cv2.GaussianBlur(citra, KERNEL_BLUR, 0)
    return [k.astype(np.float32) for k in cv2.split(cv2.cvtColor(halus, cv2.COLOR_BGR2HSV))]


def _permukaan(kanal, latar):
    """Mencocokkan permukaan kuadrat pada piksel latar (least squares).

    Hasilnya adalah perkiraan nilai latar di setiap titik, sehingga cahaya yang
    tidak merata (satu sisi lebih gelap) ikut diperhitungkan.
    """
    t, l = kanal.shape
    y, x = np.mgrid[0:t, 0:l].astype(np.float32)
    x, y = x / l - 0.5, y / t - 0.5
    suku = [np.ones_like(x), x, y, x * y, x * x, y * y]

    contoh = latar[::8, ::8]
    M = np.stack([s[::8, ::8][contoh] for s in suku], axis=1)
    koef = np.linalg.lstsq(M, kanal[::8, ::8][contoh], rcond=None)[0]
    return sum(k * s for k, s in zip(koef, suku))


def perkirakan_latar(H, S, V):
    """Memperkirakan warna latar dari tepi foto.

    Mengembalikan hue latar (satu angka) serta permukaan saturasi dan kecerahan.
    """
    tepi = np.zeros(S.shape, dtype=bool)
    e = int(LEBAR_TEPI * S.shape[1])
    tepi[:e] = tepi[-e:] = True
    tepi[:, :e] = tepi[:, -e:] = True

    # Mulai dari piksel yang mirip tepi, lalu buang piksel objek secara bertahap.
    latar = (abs(S - np.median(S[tepi])) < 45) & (abs(V - np.median(V[tepi])) < 60)
    for _ in range(3):
        S_latar, V_latar = _permukaan(S, latar), _permukaan(V, latar)
        latar = (abs(S - S_latar) < 25) & (abs(V - V_latar) < 30)

    # Rata-rata melingkar, karena hue merah berada di dua ujung (0 dan 180).
    sudut = H[latar] * np.pi / 90
    H_latar = (np.arctan2(np.sin(sudut).mean(), np.cos(sudut).mean()) * 90 / np.pi) % 180
    return float(H_latar), S_latar, V_latar
