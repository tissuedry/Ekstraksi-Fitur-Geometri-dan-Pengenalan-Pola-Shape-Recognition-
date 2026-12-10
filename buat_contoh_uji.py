"""Membuat gambar uji coba tambahan di folder contoh_uji/ beserta kunci jawabannya.

Berbeda dari dataset/ (dipakai untuk evaluasi utama), gambar di sini menguji
kondisi yang lebih sulit: latar putih, gaya gambar tangan, banyak objek kecil,
bentuk di luar 5 kelas, JPG + noise, gambar kosong, dan objek bersentuhan.

Jalankan:
    python buat_contoh_uji.py
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from generate_dataset import bintang, persegi_panjang, poligon_beraturan

FOLDER = Path(__file__).resolve().parent / "contoh_uji"
KELAS = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]
TIDAK_DIKENAL = "tidak dikenal"


def isi(img, titik, warna=255):
    cv2.fillPoly(img, [np.array(titik, dtype=np.float64).round().astype(np.int32)], warna)


def kunci(keterangan, **jumlah):
    hasil = {k: jumlah.get(k, 0) for k in KELAS}
    hasil[TIDAK_DIKENAL] = jumlah.get("tidak_dikenal", 0)
    return {"keterangan": keterangan, "jumlah": hasil}


def goyang(titik, rng, amplitudo, per_sisi=12):
    """Meniru garis tangan: setiap sisi dipecah dan digeser acak sedikit."""
    hasil = []
    n = len(titik)
    for i in range(n):
        (x1, y1), (x2, y2) = titik[i], titik[(i + 1) % n]
        panjang = math.hypot(x2 - x1, y2 - y1)
        nx, ny = -(y2 - y1) / panjang, (x2 - x1) / panjang
        for j in range(per_sisi):
            t = j / per_sisi
            geser = 0 if j == 0 else rng.normal(0, amplitudo)
            hasil.append((x1 + t * (x2 - x1) + geser * nx, y1 + t * (y2 - y1) + geser * ny))
    return hasil


def lingkaran_tangan(cx, cy, r, rng, amplitudo):
    sudut = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    jari = r + np.convolve(rng.normal(0, amplitudo, 72), np.ones(5) / 5, mode="same")
    return list(zip(cx + jari * np.cos(sudut), cy + jari * np.sin(sudut)))


def contoh_01():
    img = np.zeros((520, 900), np.uint8)
    cv2.circle(img, (110, 120), 75, 255, -1)
    cv2.circle(img, (790, 400), 45, 255, -1)
    isi(img, [(230, 200), (330, 200), (280, 40)])                       # sama kaki
    isi(img, [(380, 210), (560, 190), (420, 60)])                       # sembarang
    isi(img, persegi_panjang(680, 120, 120, 120, 10))                   # persegi
    isi(img, persegi_panjang(140, 400, 200, 90, -25))                   # persegi panjang
    isi(img, bintang(400, 380, 100, 15))
    isi(img, poligon_beraturan(610, 390, 70, 5, 20))
    return img, kunci("Campuran 8 objek: segitiga sama kaki dan sembarang, persegi dan persegi "
                      "panjang miring, dua lingkaran beda ukuran.",
                      lingkaran=2, segitiga=2, kotak=2, bintang=1, segilima=1)


def contoh_02():
    img = np.full((460, 820), 255, np.uint8)
    cv2.circle(img, (120, 130), 80, 0, -1)
    isi(img, poligon_beraturan(410, 150, 95, 3), 0)
    isi(img, persegi_panjang(690, 130, 150, 110), 0)
    isi(img, bintang(250, 330, 105, 0), 0)
    isi(img, poligon_beraturan(560, 330, 95, 5), 0)
    return img, kunci("Latar PUTIH, objek hitam (kebalikan asumsi soal). Di aplikasi warnanya "
                      "dibalik otomatis; di main.py hasilnya akan salah.",
                      lingkaran=1, segitiga=1, kotak=1, bintang=1, segilima=1)


def contoh_03():
    rng = np.random.default_rng(3)
    img = np.zeros((480, 880), np.uint8)
    isi(img, lingkaran_tangan(130, 130, 85, rng, 2.5))
    isi(img, goyang([(270, 220), (470, 220), (350, 40)], rng, 1.5))
    isi(img, goyang(persegi_panjang(660, 130, 210, 140, 5), rng, 1.5))
    isi(img, goyang(bintang(250, 360, 105, 8), rng, 1.0, per_sisi=4))
    isi(img, goyang(poligon_beraturan(570, 360, 100, 5, -6), rng, 1.5))
    return img, kunci("Meniru gambar tangan (MS Paint): sisi tidak lurus sempurna, "
                      "lingkaran sedikit penyok.",
                      lingkaran=1, segitiga=1, kotak=1, bintang=1, segilima=1)


def contoh_04():
    rng = np.random.default_rng(4)
    img = np.zeros((500, 900), np.uint8)
    urutan = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"] * 4
    rng.shuffle(urutan)
    for i, kelas in enumerate(urutan):
        cx, cy = 90 + (i % 5) * 180, 70 + (i // 5) * 120
        r = int(rng.integers(14, 30))
        rot = float(rng.uniform(0, 360))
        if kelas == "lingkaran":
            cv2.circle(img, (cx, cy), r, 255, -1)
        elif kelas == "segitiga":
            isi(img, poligon_beraturan(cx, cy, r, 3, rot))
        elif kelas == "kotak":
            isi(img, persegi_panjang(cx, cy, 1.5 * r, 1.5 * r * rng.uniform(0.5, 1), rot))
        elif kelas == "bintang":
            isi(img, bintang(cx, cy, r, rot))
        else:
            isi(img, poligon_beraturan(cx, cy, r, 5, rot))
    return img, kunci("20 objek kecil (r 14-29 px) dengan rotasi acak, masing-masing kelas 4 buah.",
                      lingkaran=4, segitiga=4, kotak=4, bintang=4, segilima=4)


def contoh_05():
    img = np.zeros((460, 880), np.uint8)
    isi(img, poligon_beraturan(130, 130, 90, 6))                         # segienam
    cv2.ellipse(img, (400, 130), (130, 60), 20, 0, 360, 255, -1)         # elips
    isi(img, [(560, 60), (830, 60), (830, 120), (640, 120), (640, 220), (560, 220)])  # bentuk L
    cv2.circle(img, (200, 350), 80, 255, -1)
    isi(img, poligon_beraturan(520, 340, 90, 3, 180))
    return img, kunci("Uji penolakan: segienam, elips, dan bentuk L bukan kelas program dan "
                      "harus dilaporkan tidak dikenal. Lingkaran dan segitiga tetap dihitung.",
                      lingkaran=1, segitiga=1, tidak_dikenal=3)


def contoh_06():
    img, info = contoh_01()
    rng = np.random.default_rng(6)
    acak = rng.random(img.shape)
    img[acak < 0.004] = 0
    img[acak > 0.996] = 255
    data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])[1]
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    info["keterangan"] = ("contoh_01 + noise garam-merica 0,8% + JPG kualitas 30. "
                          "Bintik noise harus dibuang oleh filter luas minimum.")
    return img, info


def contoh_07():
    return np.zeros((300, 500), np.uint8), kunci("Gambar kosong: semua hitungan harus 0.")


def contoh_08():
    img = np.zeros((360, 820), np.uint8)
    cv2.circle(img, (120, 180), 80, 255, -1)
    cv2.circle(img, (279, 180), 80, 255, -1)                             # menempel
    isi(img, persegi_panjang(520, 180, 120, 120))
    isi(img, persegi_panjang(639, 180, 120, 120))                        # menempel
    return img, kunci("SENGAJA GAGAL (di luar asumsi soal): dua lingkaran menempel dan dua persegi "
                      "menempel. Persegi yang menempel menyatu menjadi satu persegi panjang.",
                      lingkaran=2, kotak=2)


CONTOH = {
    "contoh_01_campuran.png": contoh_01,
    "contoh_02_latar_putih.png": contoh_02,
    "contoh_03_gaya_tangan.png": contoh_03,
    "contoh_04_banyak_kecil.png": contoh_04,
    "contoh_05_penolakan.png": contoh_05,
    "contoh_06_noise_jpg.jpg": contoh_06,
    "contoh_07_kosong.png": contoh_07,
    "contoh_08_bersentuhan.png": contoh_08,
}


def main():
    FOLDER.mkdir(exist_ok=True)
    semua_kunci = {}
    for nama, buat in CONTOH.items():
        img, info = buat()
        cv2.imwrite(str(FOLDER / nama), img)
        semua_kunci[nama] = info
        print(f"Dibuat {nama}")
    with open(FOLDER / "kunci_jawaban.json", "w", encoding="utf-8") as f:
        json.dump(semua_kunci, f, indent=2, ensure_ascii=False)
    print(f"Kunci jawaban disimpan: {FOLDER / 'kunci_jawaban.json'}")


if __name__ == "__main__":
    main()
