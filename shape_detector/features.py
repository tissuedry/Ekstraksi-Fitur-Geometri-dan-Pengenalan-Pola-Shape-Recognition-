"""Langkah 3: ekstraksi fitur bentuk (shape descriptors).

Empat fitur yang dipakai:
- Verteks (V)      : jumlah titik sudut setelah kontur disederhanakan.
- Soliditas (S)    : luas objek / luas convex hull. Bintang ~0.5, bentuk cembung ~1.
- Sirkularitas (C) : 4*pi*luas / keliling^2. Lingkaran mendekati 1.
- Rasio aspek (AR) : dihitung dengan Karhunen-Loeve Transform (KLT / PCA).

Materi: Image Transform - Karhunen Loeve Transform
Koordinat (x, y) setiap piksel objek diperlakukan sebagai populasi vektor 2D.
Eigenvalue matriks kovariansnya menyatakan sebaran piksel pada sumbu utama objek,
sehingga sqrt(lambda1 / lambda2) adalah rasio panjang terhadap lebar yang tidak
terpengaruh rotasi.
"""

import math

import cv2
import numpy as np

# Toleransi penyederhanaan kontur = 3% dari keliling.
# 0.02 membuat segilima kecil terbaca 6 verteks; 0.04 membuat lingkaran kecil terbaca 4.
RASIO_EPSILON = 0.03


def jumlah_verteks(kontur, keliling, rasio_epsilon=RASIO_EPSILON):
    poligon = cv2.approxPolyDP(kontur, rasio_epsilon * keliling, True)
    return len(poligon)


def soliditas(kontur, luas):
    luas_hull = cv2.contourArea(cv2.convexHull(kontur))
    return luas / luas_hull if luas_hull > 0 else 0.0


def sirkularitas(luas, keliling):
    return (4 * math.pi * luas) / (keliling ** 2) if keliling > 0 else 0.0


def rasio_aspek_klt(mask_objek):
    """Rasio aspek dari eigenvalue matriks kovarians (KLT).

    Langkah sesuai slide KLT:
      1. x_k = vektor koordinat (x, y) tiap piksel objek
      2. m_x = rata-rata vektor
      3. C_x = (1/M) * sum (x_k - m_x)(x_k - m_x)^T
      4. eigenvalue C_x diurutkan dari terbesar: lambda1 >= lambda2
    """
    ys, xs = np.nonzero(mask_objek)
    vektor = np.stack([xs, ys], axis=1).astype(np.float64)

    m_x = vektor.mean(axis=0)
    selisih = vektor - m_x
    C_x = (selisih.T @ selisih) / len(vektor)

    lambda1, lambda2 = sorted(np.linalg.eigvalsh(C_x), reverse=True)
    if lambda2 <= 0:
        return float("inf")
    return math.sqrt(lambda1 / lambda2)


def ekstraksi_fitur(kontur, ukuran_citra, rasio_epsilon=RASIO_EPSILON):
    luas = cv2.contourArea(kontur)
    keliling = cv2.arcLength(kontur, True)

    mask = np.zeros(ukuran_citra, dtype=np.uint8)
    cv2.drawContours(mask, [kontur], -1, 255, thickness=-1)

    momen = cv2.moments(kontur)
    if momen["m00"] > 0:
        pusat = (int(momen["m10"] / momen["m00"]), int(momen["m01"] / momen["m00"]))
    else:
        x, y, w, h = cv2.boundingRect(kontur)
        pusat = (x + w // 2, y + h // 2)

    return {
        "luas": luas,
        "keliling": keliling,
        "verteks": jumlah_verteks(kontur, keliling, rasio_epsilon),
        "soliditas": soliditas(kontur, luas),
        "sirkularitas": sirkularitas(luas, keliling),
        "rasio_aspek": rasio_aspek_klt(mask),
        "pusat": pusat,
    }
