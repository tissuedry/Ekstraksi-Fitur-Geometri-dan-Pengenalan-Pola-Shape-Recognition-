"""Program deteksi dan penghitungan bentuk geometri 2D pada citra biner.

Contoh:
    python main.py dataset/uji_01.png
    python main.py dataset/uji_01.png --debug --show
    python main.py dataset              (semua gambar dalam folder)
"""

import argparse
import sys
from pathlib import Path

import cv2

from shape_detector import deteksi, format_output
from shape_detector.classifier import TIDAK_DIKENAL
from shape_detector.visualize import gambar_overlay, simpan_citra

FOLDER_PROYEK = Path(__file__).resolve().parent
EKSTENSI = {".png", ".jpg", ".jpeg", ".bmp"}


def kumpulkan_citra(target):
    target = Path(target)
    if not target.is_absolute() and not target.exists():
        target = FOLDER_PROYEK / target
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.suffix.lower() in EKSTENSI)
    if target.is_file():
        return [target]
    sys.exit(f"File atau folder tidak ditemukan: {target}")


def cetak_tabel_fitur(hasil):
    print(f"  {'No':>3}  {'Kelas':<26} {'V':>3} {'Soliditas':>10} {'Sirkularitas':>13} {'Rasio(KLT)':>11} {'Luas':>9}")
    for obj in hasil:
        f = obj["fitur"]
        kelas = obj["kelas"] + (f" ({obj['keterangan']})" if obj["keterangan"] else "")
        print(f"  {obj['no']:>3}  {kelas:<26} {f['verteks']:>3} {f['soliditas']:>10.3f} "
              f"{f['sirkularitas']:>13.3f} {f['rasio_aspek']:>11.3f} {f['luas']:>9.0f}")


def main():
    parser = argparse.ArgumentParser(description="Deteksi bentuk geometri 2D (rule-based, tanpa ML)")
    parser.add_argument("input", nargs="?", default="dataset",
                        help="path gambar atau folder (default: dataset)")
    parser.add_argument("--output", default="output",
                        help="folder untuk menyimpan gambar overlay (default: output)")
    parser.add_argument("--debug", action="store_true",
                        help="tampilkan tabel nilai fitur setiap objek")
    parser.add_argument("--show", action="store_true",
                        help="tampilkan jendela overlay (tekan tombol apa saja untuk lanjut)")
    args = parser.parse_args()

    folder_output = Path(args.output)
    if not folder_output.is_absolute():
        folder_output = FOLDER_PROYEK / folder_output

    for path in kumpulkan_citra(args.input):
        citra_gray, hasil, jumlah = deteksi(path)

        print(f"\n[{path.name}]")
        print(format_output(jumlah))
        if jumlah[TIDAK_DIKENAL]:
            print(f"Objek tidak dikenal: {jumlah[TIDAK_DIKENAL]}")
        if args.debug:
            cetak_tabel_fitur(hasil)

        overlay = gambar_overlay(citra_gray, hasil)
        path_simpan = folder_output / f"{path.stem}_hasil.png"
        simpan_citra(path_simpan, overlay)
        print(f"Overlay disimpan: {path_simpan}")

        if args.show:
            cv2.imshow(f"Hasil - {path.name}", overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
