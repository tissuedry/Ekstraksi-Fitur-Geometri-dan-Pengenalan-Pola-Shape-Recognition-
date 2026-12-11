"""Aplikasi Streamlit untuk mencoba detektor bentuk secara langsung.

Jalankan:
    streamlit run app.py

Pilih gambar contoh (dataset/ dan contoh_uji/) atau unggah gambar sendiri. Hasilnya ditampilkan
lengkap dengan nilai fitur dan alasan klasifikasi setiap objek.

Semua ambang bisa diubah di panel kiri tanpa mengubah kode. Nilai bawaannya
adalah konstanta di shape_detector/*.py.
"""

from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from shape_detector import KELAS, format_output
from shape_detector.classifier import TIDAK_DIKENAL
from shape_detector.detector import PARAM_BAWAAN, deteksi_array
from shape_detector.preprocess import baca_citra, binarisasi
from shape_detector.visualize import gambar_overlay

FOLDER_PROYEK = Path(__file__).resolve().parent
FOLDER_DATASET = FOLDER_PROYEK / "dataset"
FOLDER_CONTOH = FOLDER_PROYEK / "contoh_uji"
EKSTENSI = {".png", ".jpg", ".jpeg", ".bmp"}
SEMUA_KELAS = KELAS + [TIDAK_DIKENAL]

# (kunci, label, min, maks, langkah, penjelasan)
SLIDER = [
    ("ambang_biner", "Ambang binarisasi", 1, 254, 1,
     "Piksel > ambang menjadi objek (putih)."),
    ("luas_minimum", "Luas minimum objek (px)", 0, 500, 5,
     "Objek lebih kecil dianggap noise dan dibuang."),
    ("rasio_epsilon", "ε penyederhanaan kontur (× keliling)", 0.005, 0.100, 0.005,
     "Makin besar, makin sedikit verteks yang tersisa."),
    ("soliditas_bintang", "Soliditas di bawah ini → bintang", 0.30, 0.95, 0.01,
     "Bintang ±0,5; bentuk cembung ±1."),
    ("sirkularitas_lingkaran", "Sirkularitas minimum lingkaran", 0.50, 1.00, 0.01,
     "Lingkaran digital bernilai 0,76–0,91."),
    ("verteks_lingkaran", "Verteks minimum lingkaran", 5, 15, 1,
     "Mencegah segienam (6 verteks) terbaca lingkaran."),
    ("rasio_lingkaran", "Rasio aspek maksimum lingkaran", 1.00, 2.00, 0.01,
     "Mencegah elips/oval terbaca lingkaran."),
    ("rasio_persegi", "Batas persegi vs persegi panjang", 1.00, 2.00, 0.01,
     "Rasio aspek di bawah ini → persegi."),
]


# ---------------------------------------------------------------- panel kiri

def kembalikan_bawaan():
    for kunci, *_ in SLIDER:
        st.session_state[f"p_{kunci}"] = PARAM_BAWAAN[kunci]


def panel_parameter():
    for kunci, *_ in SLIDER:
        st.session_state.setdefault(f"p_{kunci}", PARAM_BAWAAN[kunci])

    with st.sidebar:
        st.header("Parameter ambang")
        st.caption("Setiap perubahan langsung dihitung ulang.")
        for kunci, label, lo, hi, langkah, bantuan in SLIDER:
            st.slider(label, lo, hi, step=langkah, help=bantuan, key=f"p_{kunci}")
        st.button("Kembalikan nilai bawaan", on_click=kembalikan_bawaan, width="stretch")

        p = {kunci: st.session_state[f"p_{kunci}"] for kunci, *_ in SLIDER}
        berubah = [k for k in p if p[k] != PARAM_BAWAAN[k]]
        if berubah:
            st.warning(f"{len(berubah)} ambang berbeda dari nilai di kode. "
                       "Hasil di laporan memakai nilai bawaan.")
        else:
            st.success("Semua ambang sama dengan nilai di kode.")
    return p


# ---------------------------------------------------------------- bantuan tampilan

def jejak_aturan(obj, p):
    """Tabel aturan yang dicek berurutan, sama dengan urutan di classifier.py."""
    f = obj["fitur"]
    V, S, C, AR = f["verteks"], f["soliditas"], f["sirkularitas"], f["rasio_aspek"]
    aturan = [
        ("bintang", f"S < {p['soliditas_bintang']:.2f}", f"S = {S:.3f}",
         S < p["soliditas_bintang"]),
        ("segitiga", "V = 3", f"V = {V}", V == 3),
        ("kotak", f"V = 4 (AR < {p['rasio_persegi']:.2f} → persegi)",
         f"V = {V}, AR = {AR:.3f}", V == 4),
        ("segilima", "V = 5", f"V = {V}", V == 5),
        ("lingkaran",
         f"V ≥ {p['verteks_lingkaran']}, C ≥ {p['sirkularitas_lingkaran']:.2f}, "
         f"AR < {p['rasio_lingkaran']:.2f}",
         f"V = {V}, C = {C:.3f}, AR = {AR:.3f}",
         V >= p["verteks_lingkaran"] and C >= p["sirkularitas_lingkaran"]
         and AR < p["rasio_lingkaran"]),
    ]
    baris = []
    ketemu = False
    for i, (kelas, syarat, nilai, cocok) in enumerate(aturan, start=1):
        if ketemu:
            status = "– tidak dicek"
        elif cocok:
            status = "✔ terpenuhi → kelas ini"
            ketemu = True
        else:
            status = "✘ tidak terpenuhi"
        baris.append({"Urutan": i, "Aturan": kelas, "Syarat": syarat,
                      "Nilai objek": nilai, "Hasil": status})
    if not ketemu:
        baris.append({"Urutan": 6, "Aturan": TIDAK_DIKENAL, "Syarat": "selain itu",
                      "Nilai objek": "", "Hasil": "✔ tidak ada aturan yang terpenuhi"})
    return baris


def tabel_fitur(hasil):
    return [{
        "No": obj["no"],
        "Kelas": obj["kelas"] + (f" ({obj['keterangan']})" if obj["keterangan"] else ""),
        "Verteks (V)": obj["fitur"]["verteks"],
        "Soliditas (S)": round(obj["fitur"]["soliditas"], 3),
        "Sirkularitas (C)": round(obj["fitur"]["sirkularitas"], 3),
        "Rasio aspek KLT (AR)": round(obj["fitur"]["rasio_aspek"], 3),
        "Luas (px)": int(obj["fitur"]["luas"]),
    } for obj in hasil]


def potong(citra, kontur, pad=12):
    x, y, w, h = cv2.boundingRect(kontur)
    tinggi, lebar = citra.shape[:2]
    return citra[max(0, y - pad):min(tinggi, y + h + pad), max(0, x - pad):min(lebar, x + w + pad)]


def ke_png(citra):
    return cv2.imencode(".png", citra)[1].tobytes()


def tampilkan_hasil(citra_gray, p, nama_unduh="hasil.png"):
    """Menjalankan deteksi dan menampilkan semua hasilnya."""
    biner = binarisasi(citra_gray, p["ambang_biner"])
    hasil, jumlah = deteksi_array(citra_gray, p)
    overlay = gambar_overlay(citra_gray, hasil)
    terisi = np.zeros_like(biner)
    cv2.drawContours(terisi, [obj["kontur"] for obj in hasil], -1, 255, thickness=-1)

    k1, k2, k3, k4 = st.columns(4)
    k1.image(citra_gray, caption="1. Citra input (grayscale)", width="stretch")
    k2.image(biner, caption=f"2. Binarisasi (ambang {p['ambang_biner']})", width="stretch")
    k3.image(terisi, caption="3. Objek yang dibaca program", width="stretch")
    k4.image(overlay, caption="4. Hasil deteksi", channels="BGR", width="stretch")
    st.caption("Gambar 3 adalah bidang yang dipakai untuk menghitung fitur. Jika sebuah garis tepi "
               "di sana hanya tampak sebagai garis tipis (tidak terisi), garisnya belum tertutup "
               "rapat: sambung celahnya di MS Paint lalu uji lagi.")

    st.code(format_output(jumlah), language=None)

    kolom = st.columns(len(SEMUA_KELAS))
    for kol, k in zip(kolom, SEMUA_KELAS):
        kol.metric(k, jumlah[k], border=True)

    if not hasil:
        st.info("Tidak ada objek terdeteksi. Pastikan latar hitam dan objek putih, "
                "atau turunkan luas minimum.")
        return

    st.subheader("Nilai fitur setiap objek")
    st.dataframe(tabel_fitur(hasil), hide_index=True)

    with st.expander("Alasan klasifikasi per objek", expanded=len(hasil) <= 2):
        st.caption("Aturan dicek dari atas; aturan pertama yang terpenuhi menentukan kelas.")
        for obj in hasil:
            kiri, kanan = st.columns([1, 4])
            kiri.image(potong(overlay, obj["kontur"]), channels="BGR",
                       caption=f"Objek {obj['no']}", width="stretch")
            with kanan:
                label = obj["kelas"] + (f" ({obj['keterangan']})" if obj["keterangan"] else "")
                st.markdown(f"**Objek {obj['no']} → {label}**")
                st.dataframe(jejak_aturan(obj, p), hide_index=True)

    st.download_button("Unduh gambar hasil (PNG)", ke_png(overlay),
                       file_name=nama_unduh, mime="image/png")


# ---------------------------------------------------------------- uji gambar

# Keterangan singkat yang tampil di daftar pilihan gambar contoh.
KETERANGAN = {
    "uji_01.png": "satu dari setiap bentuk",
    "uji_02.png": "variasi segitiga dan kotak",
    "uji_03.png": "bentuk yang diputar",
    "uji_04.png": "ukuran besar sampai sangat kecil",
    "uji_05.png": "satu bintang",
    "contoh_01_campuran.png": "campuran 8 objek",
    "contoh_03_gaya_tangan.png": "mirip gambar tangan",
    "contoh_04_banyak_kecil.png": "20 objek kecil",
    "contoh_05_penolakan.png": "ada bentuk di luar 5 kelas",
}


def daftar_contoh():
    """Semua gambar contoh: {nama file: path}."""
    return {path.name: path
            for folder in (FOLDER_DATASET, FOLDER_CONTOH) if folder.exists()
            for path in sorted(folder.iterdir()) if path.suffix.lower() in EKSTENSI}


def label_contoh(nama):
    return f"{nama} ({KETERANGAN[nama]})" if nama in KETERANGAN else nama


def uji_gambar(p):
    """Gambar unggahan didahulukan; tanpa unggahan, dipakai gambar contoh yang dipilih."""
    contoh = daftar_contoh()
    kiri, kanan = st.columns(2)
    with kanan:
        berkas = st.file_uploader("Atau unggah gambar sendiri", type=["png", "jpg", "jpeg", "bmp"],
                                  help="Latar hitam dan objek putih yang terisi penuh.")
    with kiri:
        nama = st.selectbox("Pilih gambar contoh", list(contoh), format_func=label_contoh,
                            disabled=berkas is not None)
        if berkas is not None:
            st.caption("Memakai gambar unggahan. Hapus unggahan untuk kembali ke gambar contoh.")

    if berkas is not None:
        nama = berkas.name
        citra = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if citra is None:
            st.error("File tidak bisa dibaca sebagai gambar.")
            return
    elif nama is not None:
        citra = baca_citra(contoh[nama])
    else:
        st.info("Belum ada gambar contoh. Unggah gambar untuk mulai.")
        return

    if float(np.median(citra)) > 127:
        st.caption("Latar terang terdeteksi, warna dibalik otomatis.")
        citra = 255 - citra

    tampilkan_hasil(citra, p, f"{Path(nama).stem}_hasil.png")


# ---------------------------------------------------------------- utama

def main():
    st.set_page_config(page_title="Deteksi Bentuk Geometri 2D", layout="wide")
    st.title("Deteksi Bentuk Geometri 2D")
    st.caption("Klasifikasi berbasis aturan, tanpa machine learning. Kelas: lingkaran, segitiga, "
               "kotak, bintang, segilima. Bentuk lain dilaporkan sebagai *tidak dikenal*.")

    uji_gambar(panel_parameter())


main()
