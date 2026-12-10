"""Langkah 4: klasifikasi berbasis aturan (rule-based).

Tidak memakai machine learning: tidak ada data latih maupun proses pelatihan.
Ambang ditentukan dari analisis geometri dan pengukuran pada bentuk uji.
Aturan dicek berurutan dari atas; aturan pertama yang terpenuhi menentukan kelas.
"""

KELAS = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]
TIDAK_DIKENAL = "tidak dikenal"

# Bintang ~0.42-0.55, bentuk cembung terendah ~0.85 (segitiga kecil).
AMBANG_SOLIDITAS_BINTANG = 0.70

# Lingkaran digital ~0.76-0.91 (makin kecil makin rendah).
AMBANG_SIRKULARITAS_LINGKARAN = 0.75

# Lingkaran tidak bersudut, sehingga penyederhanaan kontur menghasilkan banyak titik
# (8 pada pengujian). Syarat >= 7 mencegah segienam (6 verteks) masuk kelas lingkaran.
VERTEKS_MINIMUM_LINGKARAN = 7

# Lingkaran ~1.00, elips 2:1 ~2.0. Mencegah elips/oval masuk kelas lingkaran.
AMBANG_RASIO_LINGKARAN = 1.20

# Persegi ~1.00, persegi panjang 1.3:1 ~1.28.
AMBANG_RASIO_PERSEGI = 1.10


def klasifikasi(fitur,
                soliditas_bintang=AMBANG_SOLIDITAS_BINTANG,
                sirkularitas_lingkaran=AMBANG_SIRKULARITAS_LINGKARAN,
                verteks_lingkaran=VERTEKS_MINIMUM_LINGKARAN,
                rasio_lingkaran=AMBANG_RASIO_LINGKARAN,
                rasio_persegi=AMBANG_RASIO_PERSEGI):
    """Mengembalikan (kelas, keterangan). Keterangan hanya untuk label overlay.

    Ambang bawaan = konstanta di atas; argumen hanya dipakai aplikasi Streamlit
    untuk mencoba nilai lain tanpa mengubah kode.
    """
    V = fitur["verteks"]
    S = fitur["soliditas"]
    C = fitur["sirkularitas"]
    AR = fitur["rasio_aspek"]

    if S < soliditas_bintang:
        return "bintang", ""
    if V == 3:
        return "segitiga", ""
    if V == 4:
        jenis = "persegi" if AR < rasio_persegi else "persegi panjang"
        return "kotak", jenis
    if V == 5:
        return "segilima", ""
    if (V >= verteks_lingkaran
            and C >= sirkularitas_lingkaran
            and AR < rasio_lingkaran):
        return "lingkaran", ""
    return TIDAK_DIKENAL, ""
