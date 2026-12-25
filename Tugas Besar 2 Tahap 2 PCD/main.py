"""Deteksi dan penghitungan alat tulis kantor pada foto.

    python main.py dataset/testing                      semua foto dalam folder
    python main.py dataset/kalibrasi/clip_1.jpg --debug tampilkan nilai fitur
    python main.py foto.jpg --tahapan                   simpan gambar tiap langkah
"""

import argparse
import sys
from pathlib import Path

import cv2

from object_detector.classifier import TIDAK_DIKENAL
from object_detector.detector import deteksi, format_output
from object_detector.visualize import gambar_overlay, gambar_tahapan, simpan

FOLDER = Path(__file__).resolve().parent
EKSTENSI = {".png", ".jpg", ".jpeg"}


def daftar_foto(target):
    target = Path(target)
    if not target.exists():
        target = FOLDER / target
    if target.is_file():
        return [target]
    if target.is_dir():
        return sorted(p for p in target.iterdir() if p.suffix.lower() in EKSTENSI)
    sys.exit(f"File atau folder tidak ditemukan: {target}")


def main():
    p = argparse.ArgumentParser(description="Deteksi alat tulis kantor (rule-based, tanpa ML)")
    p.add_argument("input", nargs="?", default="dataset/testing", help="foto atau folder")
    p.add_argument("--debug", action="store_true", help="cetak nilai fitur setiap objek")
    p.add_argument("--tahapan", action="store_true", help="simpan gambar 6 langkah pipeline")
    p.add_argument("--show", action="store_true", help="tampilkan jendela hasil")
    args = p.parse_args()

    foto = daftar_foto(args.input)
    if not foto:
        sys.exit(f"Belum ada foto .png/.jpg/.jpeg di {args.input}")

    for path in foto:
        hasil, jumlah, tahap = deteksi(path)
        print(f"\n[{path.name}]")
        print(format_output(jumlah))
        if jumlah[TIDAK_DIKENAL]:
            print(f"Objek tidak dikenal: {jumlah[TIDAK_DIKENAL]}")
        if args.debug:
            for no, obj in enumerate(hasil, 1):
                f = obj["fitur"]
                print(f"  {no}. {obj['kelas']:<13} rasio_aspek={f['rasio_aspek']:.2f} "
                      f"soliditas={f['soliditas']:.2f} rasio_lubang={f['rasio_lubang']:.2f}")

        overlay = gambar_overlay(tahap["asli"], hasil)
        tujuan = FOLDER / "output" / (path.parent.name or "lain")
        simpan(tujuan / f"{path.stem}_hasil.jpg", overlay)
        if args.tahapan:
            simpan(tujuan / f"{path.stem}_tahapan.jpg", gambar_tahapan(tahap, overlay))
        if args.show:
            cv2.imshow(path.name, overlay)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    print(f"\nGambar hasil disimpan di {FOLDER / 'output'}")


if __name__ == "__main__":
    main()
