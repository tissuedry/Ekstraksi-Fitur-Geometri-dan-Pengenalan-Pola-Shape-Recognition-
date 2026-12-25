"""Menghitung akurasi pada foto testing dengan dataset/ground_truth.json.

Kunci pada JSON adalah nama file tanpa ekstensi. Kelas yang tidak ditulis dianggap 0.
"""

import json
import sys

from main import FOLDER, daftar_foto
from object_detector.classifier import KELAS, TIDAK_DIKENAL
from object_detector.detector import deteksi


def main():
    kunci = json.loads((FOLDER / "dataset" / "ground_truth.json").read_text(encoding="utf-8"))
    foto = {p.stem: p for p in daftar_foto("dataset/testing")}
    if not foto:
        sys.exit("Folder dataset/testing masih kosong.")
    for nama in sorted(set(foto) - set(kunci)):
        print(f"PERINGATAN {foto[nama].name} belum ada di ground_truth.json, dilewati")
    for nama in sorted(set(kunci) - set(foto)):
        print(f"PERINGATAN foto {nama} belum ada di dataset/testing")

    baris = [f"{'Foto':<16}" + "".join(f"{k:>12}" for k in KELAS) + f"{'lain':>6}  Status"]
    foto_benar = objek = benar = lebih = 0
    diuji = [n for n in kunci if n in foto]
    for nama in diuji:
        _, jumlah, _ = deteksi(foto[nama])
        asli = {k: kunci[nama].get(k, 0) for k in KELAS}
        cocok = all(jumlah[k] == asli[k] for k in KELAS) and not jumlah[TIDAK_DIKENAL]
        foto_benar += cocok
        objek += sum(asli.values())
        tepat = sum(min(jumlah[k], asli[k]) for k in KELAS)
        benar += tepat
        lebih += sum(jumlah.values()) - tepat
        baris.append(f"{nama:<16}" + "".join(f"{jumlah[k]}/{asli[k]}".rjust(12) for k in KELAS)
                     + f"{jumlah[TIDAK_DIKENAL]:>6}  {'BENAR' if cocok else 'SALAH'}")
    if diuji:
        baris += ["", "Isi sel: terdeteksi/sebenarnya",
                  f"Foto yang seluruhnya benar : {foto_benar}/{len(diuji)}",
                  f"Objek terhitung benar      : {benar}/{objek} ({100 * benar / objek:.1f}%)",
                  f"Deteksi salah/berlebih     : {lebih}"]
    teks = "\n".join(baris)
    print(teks)
    (FOLDER / "output").mkdir(exist_ok=True)
    (FOLDER / "output" / "evaluasi.txt").write_text(teks + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
