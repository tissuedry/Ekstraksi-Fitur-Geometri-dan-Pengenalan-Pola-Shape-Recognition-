"""Menggabungkan semua langkah."""

from .classifier import KELAS, TIDAK_DIKENAL, klasifikasi
from .features import ekstraksi_fitur
from .preprocess import baca_citra, ke_hsv, perkirakan_latar, samakan_ukuran
from .segmentation import binarisasi, cari_objek, morfologi, peta_beda


def deteksi(path):
    return deteksi_array(baca_citra(path))


def deteksi_array(citra):
    """Mengembalikan (hasil, jumlah, tahap). tahap berisi citra tiap langkah."""
    citra = samakan_ukuran(citra)
    H, S, V = ke_hsv(citra)
    beda = peta_beda(H, S, V, perkirakan_latar(H, S, V))
    biner, ambang = binarisasi(beda)
    bersih = morfologi(biner)

    hasil = []
    for kontur, lubang in cari_objek(bersih):
        fitur = ekstraksi_fitur(kontur, lubang, bersih.shape)
        hasil.append({"kelas": klasifikasi(fitur), "fitur": fitur,
                      "kontur": kontur, "lubang": lubang})

    jumlah = {k: 0 for k in KELAS + [TIDAK_DIKENAL]}
    for obj in hasil:
        jumlah[obj["kelas"]] += 1
    tahap = {"asli": citra, "beda": beda, "biner": biner, "bersih": bersih, "ambang": ambang}
    return hasil, jumlah, tahap


def format_output(jumlah):
    """Format standar soal bagian A.4."""
    return "Hasil Deteksi Objek: " + "; ".join(f"{k}={jumlah[k]}" for k in KELAS)
