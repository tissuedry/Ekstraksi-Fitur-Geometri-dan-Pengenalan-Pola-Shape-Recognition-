"""Membuat dataset uji mandiri (latar hitam, objek putih) beserta kunci jawabannya.

Setiap gambar didefinisikan sebagai daftar bentuk. Kunci jawaban (ground_truth.json)
dihitung langsung dari daftar ini, sehingga selalu cocok dengan isi gambar.

Jalankan:
    python generate_dataset.py
"""

import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

FOLDER_DATASET = Path(__file__).resolve().parent / "dataset"
KELAS = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]


# ---------- pembuat titik sudut ----------

def poligon_beraturan(cx, cy, r, n, rotasi_derajat=0):
    """n titik sudut berjarak r dari pusat; titik pertama mengarah ke atas."""
    rot = math.radians(rotasi_derajat)
    return [(cx + r * math.cos(rot + 2 * math.pi * i / n - math.pi / 2),
             cy + r * math.sin(rot + 2 * math.pi * i / n - math.pi / 2)) for i in range(n)]


def bintang(cx, cy, r_luar, rotasi_derajat=0, rasio_dalam=0.4):
    """Bintang 5 sudut: titik luar dan titik dalam bergantian."""
    rot = math.radians(rotasi_derajat)
    titik = []
    for i in range(10):
        r = r_luar if i % 2 == 0 else r_luar * rasio_dalam
        a = rot + 2 * math.pi * i / 10 - math.pi / 2
        titik.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return titik


def persegi_panjang(cx, cy, lebar, tinggi, rotasi_derajat=0):
    return cv2.boxPoints(((cx, cy), (lebar, tinggi), rotasi_derajat)).tolist()


# ---------- definisi bentuk: (kelas, fungsi_gambar) ----------

def L(cx, cy, r):
    return ("lingkaran", lambda img: cv2.circle(img, (cx, cy), r, 255, -1))


def P(kelas, titik):
    pts = np.array(titik, dtype=np.float64).round().astype(np.int32)
    return (kelas, lambda img: cv2.fillPoly(img, [pts], 255))


DATASET = {
    # 1. Satu objek dari setiap kelas, ukuran sedang, tanpa rotasi
    "uji_01.png": ((800, 500), [
        L(130, 150, 70),
        P("segitiga", poligon_beraturan(400, 165, 85, 3)),
        P("kotak", persegi_panjang(670, 150, 130, 130)),
        P("bintang", bintang(250, 370, 95)),
        P("segilima", poligon_beraturan(560, 375, 85, 5)),
    ]),

    # 2. Variasi dalam kelas: 3 jenis segitiga, persegi dan persegi panjang
    "uji_02.png": ((800, 520), [
        P("segitiga", poligon_beraturan(120, 150, 80, 3)),                 # sama sisi
        P("segitiga", [(260, 230), (260, 70), (420, 230)]),                # siku-siku
        P("segitiga", [(490, 230), (770, 230), (540, 150)]),               # tumpul
        P("kotak", persegi_panjang(200, 400, 140, 140)),                   # persegi
        P("kotak", persegi_panjang(550, 400, 260, 120)),                   # persegi panjang
    ]),

    # 3. Objek diputar dengan sudut acak
    "uji_03.png": ((800, 540), [
        P("kotak", persegi_panjang(130, 140, 130, 130, 30)),
        P("kotak", persegi_panjang(400, 140, 220, 100, 45)),
        P("segitiga", poligon_beraturan(660, 150, 85, 3, 25)),
        P("bintang", bintang(130, 400, 95, 20)),
        P("segilima", poligon_beraturan(400, 405, 85, 5, 33)),
        L(650, 405, 75),
    ]),

    # 4. Campuran objek besar, kecil (r 13-18 px), dan sangat kecil (r 6-8 px)
    "uji_04.png": ((880, 620), [
        L(140, 160, 100),
        P("bintang", bintang(430, 165, 115, 10)),
        P("segilima", poligon_beraturan(730, 160, 75, 5, 12)),
        P("segitiga", poligon_beraturan(90, 380, 16, 3)),                  # kecil
        P("kotak", persegi_panjang(260, 380, 26, 26)),                     # kecil
        L(430, 380, 13),                                                   # kecil
        P("segilima", poligon_beraturan(600, 380, 16, 5)),                 # kecil
        P("bintang", bintang(770, 380, 18)),                               # kecil
        P("kotak", persegi_panjang(90, 540, 30, 16, 20)),                  # kecil
        P("segitiga", poligon_beraturan(260, 540, 8, 3)),                  # sangat kecil
        L(430, 540, 6),                                                    # sangat kecil
        P("kotak", persegi_panjang(680, 515, 110, 110, 15)),
    ]),

    # 5. Satu objek saja
    "uji_05.png": ((800, 600), [
        P("bintang", bintang(400, 310, 200, 0)),
    ]),
}

# 6. Salinan uji_03 dalam format JPG kualitas rendah (kompresi lossy)
SALINAN_JPG = ("uji_03.png", "uji_06.jpg", 25)


def buat_gambar(ukuran, bentuk_list):
    lebar, tinggi = ukuran
    img = np.zeros((tinggi, lebar), dtype=np.uint8)
    for _, gambar in bentuk_list:
        gambar(img)
    return img


def periksa_tidak_bersentuhan(nama, img, jumlah_bentuk):
    """Memastikan setiap bentuk terpisah (jumlah kontur = jumlah bentuk)."""
    kontur, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(kontur) != jumlah_bentuk:
        raise RuntimeError(f"{nama}: {len(kontur)} kontur, seharusnya {jumlah_bentuk}. "
                           "Ada bentuk yang bersentuhan atau keluar kanvas.")


def main():
    FOLDER_DATASET.mkdir(exist_ok=True)
    kunci = {}

    for nama, (ukuran, bentuk_list) in DATASET.items():
        img = buat_gambar(ukuran, bentuk_list)
        periksa_tidak_bersentuhan(nama, img, len(bentuk_list))
        cv2.imwrite(str(FOLDER_DATASET / nama), img)

        hitung = Counter(kelas for kelas, _ in bentuk_list)
        kunci[nama] = {k: hitung.get(k, 0) for k in KELAS}
        print(f"Dibuat {nama:<12} {len(bentuk_list):>2} objek")

    sumber, tujuan, kualitas = SALINAN_JPG
    img = cv2.imread(str(FOLDER_DATASET / sumber), cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(str(FOLDER_DATASET / tujuan), img, [cv2.IMWRITE_JPEG_QUALITY, kualitas])
    kunci[tujuan] = dict(kunci[sumber])
    print(f"Dibuat {tujuan:<12} salinan {sumber}, JPG kualitas {kualitas}")

    with open(FOLDER_DATASET / "ground_truth.json", "w", encoding="utf-8") as f:
        json.dump(kunci, f, indent=2)
    print(f"Kunci jawaban disimpan: {FOLDER_DATASET / 'ground_truth.json'}")


if __name__ == "__main__":
    main()
