"""Langkah 8: overlay hasil dan gambar tahapan untuk laporan."""

from pathlib import Path

import cv2
import numpy as np

WARNA = {   # BGR
    "isi_hekter": (255, 200, 0), "spidol": (0, 255, 255), "stabilo": (0, 140, 255),
    "clip": (0, 255, 0), "push_pin": (255, 120, 255), "tidak_dikenal": (0, 0, 255),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _teks(img, teks, x, y, warna, skala=0.8):
    (l, t), _ = cv2.getTextSize(teks, FONT, skala, 2)
    x = max(4, min(x, img.shape[1] - l - 4))
    cv2.rectangle(img, (x - 4, y - t - 6), (x + l + 4, y + 8), (0, 0, 0), -1)
    cv2.putText(img, teks, (x, y), FONT, skala, warna, 2, cv2.LINE_AA)


def gambar_overlay(citra, hasil):
    img = citra.copy()
    for no, obj in enumerate(hasil, 1):
        warna = WARNA[obj["kelas"]]
        cv2.drawContours(img, [obj["kontur"]], -1, warna, 3)
        # Label di titik teratas objek; di titik terbawah bila ruang atas tidak cukup.
        titik = obj["kontur"][:, 0]
        x, y = titik[titik[:, 1].argmin()]
        if y > 45:
            _teks(img, f"{no}. {obj['kelas']}", int(x) - 60, int(y) - 14, warna)
        else:
            x, y = titik[titik[:, 1].argmax()]
            _teks(img, f"{no}. {obj['kelas']}", int(x) - 60, min(int(y) + 32, img.shape[0] - 12), warna)
    return img


def gambar_tahapan(tahap, overlay):
    """Enam panel berurutan: dari citra asli sampai hasil akhir."""
    kontur = tahap["asli"].copy()
    k, _ = cv2.findContours(tahap["bersih"], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(kontur, k, -1, (0, 255, 0), 2)
    panel = [
        ("1. Citra asli", tahap["asli"]),
        ("2. Beda dari latar", cv2.normalize(tahap["beda"], None, 0, 255, cv2.NORM_MINMAX)),
        (f"3. Threshold Otsu ({tahap['ambang']:.0f})", tahap["biner"]),
        ("4. Opening + closing", tahap["bersih"]),
        ("5. Kontur dan lubang", kontur),
        ("6. Hasil akhir", overlay),
    ]
    jadi = []
    for judul, img in panel:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        skala = 560 / img.shape[0]
        img = cv2.resize(img, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
        img = cv2.copyMakeBorder(img, 44, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, judul, (10, 30), FONT, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
        jadi.append(img)
    return np.vstack([np.hstack(jadi[:3]), np.hstack(jadi[3:])])


def simpan(path, citra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, citra)[1].tofile(str(path))
