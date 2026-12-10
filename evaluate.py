"""Membandingkan hasil program dengan kunci jawaban (dataset/ground_truth.json).

Jalankan:
    python evaluate.py

Hasil dicetak ke terminal dan disimpan ke output/evaluasi.txt untuk bahan laporan.
"""

import json
from pathlib import Path

from shape_detector import KELAS, deteksi
from shape_detector.classifier import TIDAK_DIKENAL

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATASET = FOLDER_PROYEK / "dataset"
FILE_LAPORAN = FOLDER_PROYEK / "output" / "evaluasi.txt"


def main():
    with open(FOLDER_DATASET / "ground_truth.json", encoding="utf-8") as f:
        kunci = json.load(f)

    baris = []
    tulis = baris.append
    singkat = {"lingkaran": "Ling", "segitiga": "Segi3", "kotak": "Kotak",
               "bintang": "Bint", "segilima": "Segi5"}

    kepala = f"{'Gambar':<12} " + " ".join(f"{singkat[k]:>7}" for k in KELAS) + f" {'T.dikenal':>9}  Status"
    tulis(kepala)
    tulis("-" * len(kepala))

    gambar_benar = 0
    total_objek = 0
    total_benar = 0

    for nama, benar in kunci.items():
        _, _, jumlah = deteksi(FOLDER_DATASET / nama)

        sel = []
        for k in KELAS:
            sel.append(f"{jumlah[k]}/{benar[k]}".rjust(7))
            total_benar += min(jumlah[k], benar[k])
        total_objek += sum(benar.values())

        sesuai = all(jumlah[k] == benar[k] for k in KELAS) and jumlah[TIDAK_DIKENAL] == 0
        gambar_benar += sesuai
        tulis(f"{nama:<12} " + " ".join(sel) + f" {jumlah[TIDAK_DIKENAL]:>9}  {'SESUAI' if sesuai else 'TIDAK SESUAI'}")

    tulis("")
    tulis("Format sel: terdeteksi/seharusnya")
    tulis(f"Gambar dengan hasil sesuai : {gambar_benar}/{len(kunci)}")
    tulis(f"Objek terhitung benar      : {total_benar}/{total_objek} "
          f"({100 * total_benar / total_objek:.1f}%)")

    teks = "\n".join(baris)
    print(teks)
    FILE_LAPORAN.parent.mkdir(exist_ok=True)
    FILE_LAPORAN.write_text(teks + "\n", encoding="utf-8")
    print(f"\nDisimpan ke {FILE_LAPORAN}")


if __name__ == "__main__":
    main()
