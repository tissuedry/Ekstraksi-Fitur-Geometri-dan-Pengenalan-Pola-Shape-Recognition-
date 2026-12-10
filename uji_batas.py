"""Uji batas kemampuan program, sebagai bahan bagian "analisis kegagalan" di laporan.

Bagian A: akurasi per ukuran objek (radius 3-20 px, 6 sudut rotasi per ukuran).
Bagian B: kasus di luar asumsi (segienam, elips, objek bersentuhan, segitiga sangat tumpul).

Jalankan:
    python uji_batas.py

Hasil dicetak ke terminal dan disimpan ke output/uji_batas.txt,
output/kasus_khusus_input.png, dan output/kasus_khusus_hasil.png.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from generate_dataset import bintang, persegi_panjang, poligon_beraturan
from shape_detector.detector import deteksi_array
from shape_detector.visualize import gambar_overlay, simpan_citra

FOLDER_OUTPUT = Path(__file__).resolve().parent / "output"
UKURAN = [3, 4, 5, 6, 8, 10, 12, 15, 20]
ROTASI = [0, 10, 20, 30, 40, 50]


def isi_poligon(img, titik):
    cv2.fillPoly(img, [np.array(titik).round().astype(np.int32)], 255)


def gambar_satu(kelas, r, rotasi):
    img = np.zeros((120, 120), dtype=np.uint8)
    c = 60
    if kelas == "lingkaran":
        cv2.circle(img, (c, c), r, 255, -1)
    elif kelas == "segitiga":
        isi_poligon(img, poligon_beraturan(c, c, r, 3, rotasi))
    elif kelas == "kotak":
        isi_poligon(img, persegi_panjang(c, c, r * 1.6, r * 1.6, rotasi))
    elif kelas == "bintang":
        isi_poligon(img, bintang(c, c, r, rotasi))
    elif kelas == "segilima":
        isi_poligon(img, poligon_beraturan(c, c, r, 5, rotasi))
    return img


def bagian_a(tulis):
    kelas_list = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]
    tulis("A. Akurasi berdasarkan ukuran objek (benar / 6 rotasi)")
    tulis("   r = jari-jari lingkaran luar (px); sisi kotak = 1.6 r")
    tulis(f"   {'r':>4} " + " ".join(f"{k:>10}" for k in kelas_list))
    for r in UKURAN:
        sel = []
        for kelas in kelas_list:
            benar = 0
            for rot in ROTASI:
                hasil, _ = deteksi_array(gambar_satu(kelas, r, rot))
                benar += len(hasil) == 1 and hasil[0]["kelas"] == kelas
            sel.append(f"{benar}/6".rjust(10))
        tulis(f"   {r:>4} " + " ".join(sel))
    tulis("   (sel kosong 0/6 dapat berarti objek terbuang oleh filter luas minimum 30 px)")


def gambar_kasus_khusus():
    """Mengembalikan (citra, daftar nama kasus) untuk bagian B."""
    img = np.zeros((300, 900), dtype=np.uint8)
    kasus = [
        ("segienam (di luar 5 kelas)", lambda: isi_poligon(img, poligon_beraturan(100, 130, 70, 6))),
        ("elips 2:1 (di luar 5 kelas)", lambda: cv2.ellipse(img, (300, 130), (90, 45), 0, 0, 360, 255, -1)),
        ("dua lingkaran bersentuhan", lambda: (cv2.circle(img, (480, 130), 50, 255, -1),
                                               cv2.circle(img, (579, 130), 50, 255, -1))),
        ("segitiga sangat tumpul (~160 derajat)",
         lambda: isi_poligon(img, [(680, 170), (880, 170), (760, 152)])),
    ]
    for _, gambar in kasus:
        gambar()
    return img, [nama for nama, _ in kasus]


def bagian_b(tulis):
    img, nama_kasus = gambar_kasus_khusus()

    hasil, _ = deteksi_array(img)
    tulis("")
    tulis("B. Kasus di luar asumsi (lihat output/kasus_khusus_hasil.png)")
    tulis("   Isi gambar: " + "; ".join(nama_kasus))
    tulis(f"   Jumlah objek terdeteksi: {len(hasil)} (seharusnya 5 bentuk fisik)")
    for obj in hasil:
        f = obj["fitur"]
        tulis(f"   {obj['no']}. {obj['kelas']:<14} V={f['verteks']:<3} S={f['soliditas']:.2f} "
              f"C={f['sirkularitas']:.2f} AR={f['rasio_aspek']:.2f}")

    simpan_citra(FOLDER_OUTPUT / "kasus_khusus_input.png", img)
    simpan_citra(FOLDER_OUTPUT / "kasus_khusus_hasil.png", gambar_overlay(img, hasil))


def main():
    baris = []
    tulis = baris.append
    bagian_a(tulis)
    bagian_b(tulis)

    teks = "\n".join(baris)
    print(teks)
    FOLDER_OUTPUT.mkdir(exist_ok=True)
    (FOLDER_OUTPUT / "uji_batas.txt").write_text(teks + "\n", encoding="utf-8")
    print(f"\nDisimpan ke {FOLDER_OUTPUT / 'uji_batas.txt'}")


if __name__ == "__main__":
    main()
