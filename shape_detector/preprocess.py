"""Langkah 1 dan 2: binarisasi dan pemisahan objek.

Materi: Segmentasi citra
- Thresholding (slide "Segmentation via Thresholding"): nilai di atas ambang = objek,
  di bawah ambang = latar.
- Prinsip region-based (slide "Region Growing"): piksel putih yang saling terhubung
  dikelompokkan menjadi satu objek.
"""

from pathlib import Path

import cv2
import numpy as np

# Citra biner hanya punya dua puncak histogram (0 dan 255), sehingga ambang tetap 127
# memberi hasil yang sama dengan threshold otomatis iteratif.
AMBANG_BINER = 127

# Objek dengan luas di bawah nilai ini dianggap noise (misalnya bintik artefak JPG).
LUAS_MINIMUM = 30


def baca_citra(path):
    """Membaca citra sebagai grayscale.

    Memakai np.fromfile + cv2.imdecode agar tetap berfungsi pada path Windows
    yang mengandung spasi atau karakter non-ASCII.
    """
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    citra = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if citra is None:
        raise ValueError(f"Gagal membaca citra: {path}")
    return citra


def binarisasi(citra_gray, ambang=AMBANG_BINER):
    """Mengubah setiap piksel menjadi tepat 0 atau 255.

    Diperlukan karena file JPG (kompresi lossy) memiliki piksel abu-abu di tepi objek.
    """
    _, biner = cv2.threshold(citra_gray, ambang, 255, cv2.THRESH_BINARY)
    return biner


def _urutan_baca(kontur):
    x, y, w, h = cv2.boundingRect(kontur)
    return ((y + h // 2) // 100, x + w // 2)


def cari_objek(citra_biner, luas_minimum=LUAS_MINIMUM):
    """Memisahkan objek dan mengambil garis batas (kontur) masing-masing.

    RETR_EXTERNAL  : hanya batas luar setiap objek.
    CHAIN_APPROX_NONE : semua titik batas disimpan (dibutuhkan untuk keliling yang akurat).
    Hasil diurutkan per baris (atas ke bawah), lalu kiri ke kanan, agar penomoran stabil.
    """
    kontur_list, _ = cv2.findContours(
        citra_biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    kontur_list = [k for k in kontur_list if cv2.contourArea(k) >= luas_minimum]
    kontur_list.sort(key=_urutan_baca)
    return kontur_list
