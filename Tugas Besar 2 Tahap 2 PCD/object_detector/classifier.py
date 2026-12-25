"""Langkah 7: klasifikasi berbasis aturan (if-else), tanpa machine learning.

Batas ditulis manual, di antara rentang dua kelas pada output/tabel_kalibrasi.md.
"""

KELAS = ["isi_hekter", "spidol", "stabilo", "clip", "push_pin"]
TIDAK_DIKENAL = "tidak_dikenal"

BATAS_LUBANG = 0.20            # clip 0.47-0.49      | kelas lain < 0.05
BATAS_SOLIDITAS = 0.70         # push_pin 0.45-0.47  | kelas lain > 0.92
BATAS_HEKTER_STABILO = 3.10    # isi_hekter 2.7-2.8  | stabilo 3.5-4.3
BATAS_STABILO_SPIDOL = 6.50    # stabilo 3.5-4.3     | spidol 9.5-10.3
RASIO_MIN, RASIO_MAKS = 2.0, 14.0   # di luar ini bukan salah satu dari 5 kelas


def klasifikasi(f):
    if f["rasio_lubang"] > BATAS_LUBANG:
        return "clip"
    if f["soliditas"] < BATAS_SOLIDITAS:
        return "push_pin"
    if not RASIO_MIN <= f["rasio_aspek"] <= RASIO_MAKS:
        return TIDAK_DIKENAL
    if f["rasio_aspek"] < BATAS_HEKTER_STABILO:
        return "isi_hekter"
    if f["rasio_aspek"] < BATAS_STABILO_SPIDOL:
        return "stabilo"
    return "spidol"
