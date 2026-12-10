"""Menggabungkan kelima langkah menjadi satu fungsi deteksi."""

from . import classifier, features, preprocess
from .classifier import KELAS, TIDAK_DIKENAL, klasifikasi
from .features import ekstraksi_fitur
from .preprocess import baca_citra, binarisasi, cari_objek

# Semua ambang yang bisa diubah, dengan nilai bawaan dari konstanta tiap modul.
PARAM_BAWAAN = {
    "ambang_biner": preprocess.AMBANG_BINER,
    "luas_minimum": preprocess.LUAS_MINIMUM,
    "rasio_epsilon": features.RASIO_EPSILON,
    "soliditas_bintang": classifier.AMBANG_SOLIDITAS_BINTANG,
    "sirkularitas_lingkaran": classifier.AMBANG_SIRKULARITAS_LINGKARAN,
    "verteks_lingkaran": classifier.VERTEKS_MINIMUM_LINGKARAN,
    "rasio_lingkaran": classifier.AMBANG_RASIO_LINGKARAN,
    "rasio_persegi": classifier.AMBANG_RASIO_PERSEGI,
}


def deteksi(path_citra):
    """Mendeteksi, mengklasifikasi, dan menghitung bentuk pada satu citra.

    Mengembalikan:
        citra_gray : citra asli (grayscale)
        hasil      : list dict per objek (no, kelas, keterangan, fitur, kontur)
        jumlah     : dict jumlah per kelas, termasuk "tidak dikenal"
    """
    citra_gray = baca_citra(path_citra)
    hasil, jumlah = deteksi_array(citra_gray)
    return citra_gray, hasil, jumlah


def deteksi_array(citra_gray, param=None):
    """Sama seperti deteksi(), tetapi menerima citra yang sudah berupa array.

    param: dict opsional untuk mengganti sebagian ambang (kunci lihat PARAM_BAWAAN).
    """
    p = {**PARAM_BAWAAN, **(param or {})}
    citra_biner = binarisasi(citra_gray, p["ambang_biner"])
    kontur_list = cari_objek(citra_biner, p["luas_minimum"])

    hasil = []
    for no, kontur in enumerate(kontur_list, start=1):
        fitur = ekstraksi_fitur(kontur, citra_biner.shape, p["rasio_epsilon"])
        kelas, keterangan = klasifikasi(
            fitur,
            soliditas_bintang=p["soliditas_bintang"],
            sirkularitas_lingkaran=p["sirkularitas_lingkaran"],
            verteks_lingkaran=p["verteks_lingkaran"],
            rasio_lingkaran=p["rasio_lingkaran"],
            rasio_persegi=p["rasio_persegi"],
        )
        hasil.append({
            "no": no,
            "kelas": kelas,
            "keterangan": keterangan,
            "fitur": fitur,
            "kontur": kontur,
        })

    jumlah = {k: 0 for k in KELAS + [TIDAK_DIKENAL]}
    for obj in hasil:
        jumlah[obj["kelas"]] += 1

    return hasil, jumlah


def format_output(jumlah):
    """Format standar sesuai soal bagian A.3."""
    isi = "; ".join(f"{k}={jumlah[k]}" for k in KELAS)
    return f"Hasil Deteksi Bentuk: {isi}"
