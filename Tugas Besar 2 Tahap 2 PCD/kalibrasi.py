"""Profil fitur: mengukur foto kalibrasi dan membuat tabel rentang tiap kelas.

Nama kelas dibaca dari nama file, misalnya push_pin_2.jpg -> push_pin.
Skrip ini hanya mengukur. Batas aturan ditulis manual di object_detector/classifier.py.
"""

import csv
import sys

from main import FOLDER, daftar_foto
from object_detector.classifier import KELAS
from object_detector.detector import deteksi
from object_detector.features import FITUR


def main():
    data = {k: [] for k in KELAS}
    baris = []
    for path in daftar_foto("dataset/kalibrasi"):
        kelas = path.stem.rsplit("_", 1)[0]
        if kelas not in data:
            sys.exit(f"{path.name}: nama kelas harus salah satu dari {KELAS}")
        hasil, _, _ = deteksi(path)
        if len(hasil) != 1:
            print(f"DILEWATI {path.name}: terdeteksi {len(hasil)} objek, seharusnya 1")
            continue
        fitur = hasil[0]["fitur"]
        data[kelas].append(fitur)
        baris.append([path.name, kelas] + [round(fitur[f], 3) for f in FITUR])

    keluar = FOLDER / "output"
    keluar.mkdir(exist_ok=True)
    with open(keluar / "fitur_kalibrasi.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["file", "kelas"] + FITUR] + baris)

    tabel = ["| Kelas | Foto | " + " | ".join(FITUR) + " |", "|---" * (len(FITUR) + 2) + "|"]
    for kelas, sampel in data.items():
        sel = []
        for f in FITUR:
            nilai = [s[f] for s in sampel]
            fmt = "{:.0f}" if f == "jumlah_lubang" else "{:.2f}"
            sel.append(f"{fmt.format(min(nilai))}-{fmt.format(max(nilai))}" if nilai else "-")
        tabel.append(f"| {kelas} | {len(sampel)} | " + " | ".join(sel) + " |")
    teks = "\n".join(tabel)
    (keluar / "tabel_kalibrasi.md").write_text(teks + "\n", encoding="utf-8")
    print(teks)
    print(f"\nDisimpan di {keluar}")


if __name__ == "__main__":
    main()
