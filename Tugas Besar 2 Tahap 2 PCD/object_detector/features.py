"""Langkah 6: ekstraksi fitur. Semua berupa perbandingan, jadi tahan skala dan rotasi."""

import math

import cv2
import numpy as np

LUBANG_MINIMUM = 0.02   # lubang < 2% luas objek dianggap tulisan/pantulan
FITUR = ["rasio_aspek", "soliditas", "rasio_lubang", "jumlah_lubang",
         "sirkularitas", "extent", "eksentrisitas"]


def ekstraksi_fitur(kontur, lubang, ukuran):
    luas = cv2.contourArea(kontur)
    keliling = cv2.arcLength(kontur, True)
    luas_lubang = [a for a in map(cv2.contourArea, lubang) if a >= LUBANG_MINIMUM * luas]
    _, (w, h), _ = cv2.minAreaRect(kontur)

    # KLT / PCA: eigenvalue matriks kovarians koordinat piksel (sama seperti Tahap 1)
    mask = np.zeros(ukuran, dtype=np.uint8)
    cv2.drawContours(mask, [kontur], -1, 255, thickness=-1)
    ys, xs = np.nonzero(mask)
    lambda2, lambda1 = np.linalg.eigvalsh(np.cov(np.stack([xs, ys])))

    return {
        "rasio_aspek": math.sqrt(lambda1 / max(lambda2, 1e-9)),
        "soliditas": luas / cv2.contourArea(cv2.convexHull(kontur)),
        "rasio_lubang": sum(luas_lubang) / luas,
        "jumlah_lubang": len(luas_lubang),
        "sirkularitas": 4 * math.pi * luas / keliling ** 2,
        "extent": luas / (w * h),                       # kotak yang ikut berputar
        "eksentrisitas": math.sqrt(1 - lambda2 / lambda1),
    }
