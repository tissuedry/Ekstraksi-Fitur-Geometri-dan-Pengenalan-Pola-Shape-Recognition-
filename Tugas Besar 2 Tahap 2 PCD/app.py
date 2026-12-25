"""Antarmuka web untuk deteksi alat tulis kantor.

    streamlit run app.py
"""

import json

import cv2
import numpy as np
import streamlit as st

from main import FOLDER, daftar_foto
from object_detector.classifier import KELAS, TIDAK_DIKENAL
from object_detector.detector import deteksi_array, format_output
from object_detector.visualize import gambar_overlay, gambar_tahapan

NAMA = {"isi_hekter": "Isi hekter", "spidol": "Spidol", "stabilo": "Stabilo",
        "clip": "Clip", "push_pin": "Push pin", TIDAK_DIKENAL: "Tidak dikenal"}


@st.cache_data(show_spinner="Mendeteksi objek...", max_entries=30)
def proses(data):
    """Menerima isi file foto. Mengembalikan gambar hasil, tahapan, jumlah, dan fitur."""
    citra = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if citra is None:
        raise ValueError("File tidak terbaca sebagai gambar.")
    hasil, jumlah, tahap = deteksi_array(citra)
    overlay = gambar_overlay(tahap["asli"], hasil)
    fitur = [{"No": no, "Kelas": NAMA[o["kelas"]],
              "Rasio aspek": o["fitur"]["rasio_aspek"],
              "Soliditas": o["fitur"]["soliditas"],
              "Rasio lubang": o["fitur"]["rasio_lubang"]} for no, o in enumerate(hasil, 1)]
    return tahap["asli"], overlay, gambar_tahapan(tahap, overlay), jumlah, fitur


def pilih_foto():
    """Mengembalikan (nama, isi file, jumlah sebenarnya atau None)."""
    sumber = st.sidebar.radio("Sumber foto", ["Foto dataset", "Unggah foto", "Kamera"])
    if sumber == "Unggah foto":
        file = st.sidebar.file_uploader("Pilih foto", type=["png", "jpg", "jpeg"])
        return (file.name, file.getvalue(), None) if file else None
    if sumber == "Kamera":
        file = st.camera_input("Ambil foto dari atas, objek tidak saling bersentuhan")
        return ("kamera.jpg", file.getvalue(), None) if file else None

    folder = st.sidebar.selectbox("Folder", ["testing", "kalibrasi"])
    foto = daftar_foto(FOLDER / "dataset" / folder)
    if not foto:
        return None
    path = st.sidebar.selectbox("Foto", foto, format_func=lambda p: p.name)
    asli = None
    if folder == "testing":
        kunci = json.loads((FOLDER / "dataset" / "ground_truth.json").read_text(encoding="utf-8"))
        asli = kunci.get(path.stem)
    return path.name, path.read_bytes(), asli


def main():
    st.set_page_config(page_title="Deteksi Alat Tulis Kantor", layout="wide")
    st.title("Deteksi Alat Tulis Kantor")
    st.write("Mengenali dan menghitung isi hekter, spidol, stabilo, clip, dan push pin "
             "dengan pengolahan citra klasik dan aturan if-else.")

    pilihan = pilih_foto()
    if pilihan is None:
        st.info("Belum ada foto. Pilih, unggah, atau ambil foto untuk memulai deteksi.")
        return
    nama, data, asli = pilihan
    try:
        citra, overlay, tahapan, jumlah, fitur = proses(data)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as e:
        st.error(f"Foto {nama} gagal diproses. Coba foto lain dengan latar polos. ({e})")
        return

    kiri, kanan = st.columns(2)
    kiri.image(citra, channels="BGR", caption=f"Foto asli: {nama}", width="stretch")
    kanan.image(overlay, channels="BGR", caption="Hasil deteksi", width="stretch")

    for kolom, k in zip(st.columns(len(KELAS)), KELAS):
        kolom.metric(NAMA[k], jumlah[k])
    st.code(format_output(jumlah), language=None)

    if not fitur:
        st.warning("Tidak ada objek terdeteksi. Pastikan latar polos dan objek tidak terpotong tepi foto.")
    if jumlah[TIDAK_DIKENAL]:
        st.warning(f"Ada {jumlah[TIDAK_DIKENAL]} objek yang tidak cocok dengan kelas mana pun.")
    if asli is not None:
        beda = [f"{NAMA[k]}: terdeteksi {jumlah[k]}, sebenarnya {asli.get(k, 0)}"
                for k in KELAS if jumlah[k] != asli.get(k, 0)]
        if beda:
            st.error("Tidak sesuai ground truth. " + "; ".join(beda))
        elif not jumlah[TIDAK_DIKENAL]:
            st.success("Jumlah sesuai ground truth.")

    st.download_button("Unduh gambar hasil", cv2.imencode(".jpg", overlay)[1].tobytes(),
                       file_name=f"{nama.rsplit('.', 1)[0]}_hasil.jpg", mime="image/jpeg")

    if fitur:
        st.subheader("Nilai fitur tiap objek")
        angka = st.column_config.NumberColumn(format="%.2f")
        st.dataframe(fitur, hide_index=True, column_config={
            "Rasio aspek": angka, "Soliditas": angka, "Rasio lubang": angka})
    with st.expander("Lihat 6 tahapan pengolahan citra"):
        st.image(tahapan, channels="BGR", width="stretch")


if __name__ == "__main__":
    main()
