"""Aplikasi Streamlit untuk mencoba detektor bentuk secara langsung.

Jalankan:
    streamlit run app.py

Isi:
- Uji gambar       : gambar dataset, contoh_uji, atau unggahan sendiri, lengkap dengan alasan
                     klasifikasi.
- Buat bentuk      : satu bentuk sintetis dengan ukuran, rotasi, noise, dan JPG yang bisa diatur.
- Evaluasi dataset : perbandingan dengan kunci jawaban (sama seperti evaluate.py).
- Uji batas        : akurasi per ukuran dan kasus di luar asumsi (sama seperti uji_batas.py).
- Cara kerja       : alur dan aturan klasifikasi dengan ambang yang sedang aktif.

Semua ambang bisa diubah di panel kiri tanpa mengubah kode. Nilai bawaannya
adalah konstanta di shape_detector/*.py.
"""

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from generate_dataset import bintang, persegi_panjang, poligon_beraturan
from shape_detector import KELAS, format_output
from shape_detector.classifier import TIDAK_DIKENAL
from shape_detector.detector import PARAM_BAWAAN, deteksi_array
from shape_detector.preprocess import baca_citra, binarisasi
from shape_detector.visualize import gambar_overlay
from uji_batas import ROTASI, UKURAN, gambar_kasus_khusus, gambar_satu, isi_poligon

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
        st.caption("Setiap perubahan langsung dihitung ulang di semua tab.")
        for kunci, label, lo, hi, langkah, bantuan in SLIDER:
            st.slider(label, lo, hi, step=langkah, help=bantuan, key=f"p_{kunci}")
        st.button("Kembalikan nilai bawaan", on_click=kembalikan_bawaan, width="stretch")

        p = {kunci: st.session_state[f"p_{kunci}"] for kunci, *_ in SLIDER}
        berubah = [k for k in p if p[k] != PARAM_BAWAAN[k]]
        if berubah:
            st.warning(f"{len(berubah)} ambang berbeda dari nilai di kode. "
                       "Hasil di README memakai nilai bawaan.")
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


def tampilkan_hasil(citra_gray, p, kunci=None, nama_unduh="hasil.png"):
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

    if kunci is not None:
        beda = [f"{k}: terdeteksi {jumlah[k]}, seharusnya {kunci.get(k, 0)}"
                for k in SEMUA_KELAS if jumlah[k] != kunci.get(k, 0)]
        if beda:
            st.error("**TIDAK SESUAI** kunci jawaban\n\n- " + "\n- ".join(beda))
        else:
            st.success("**SESUAI** kunci jawaban: jumlah setiap bentuk cocok.")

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


# ---------------------------------------------------------------- tab

def tab_uji_gambar(p):
    sumber = st.radio("Sumber gambar",
                      ["Gambar dataset", "Contoh uji coba", "Unggah gambar sendiri"],
                      horizontal=True)

    if sumber == "Contoh uji coba":
        file_kunci = FOLDER_CONTOH / "kunci_jawaban.json"
        if not file_kunci.exists():
            st.warning("Folder contoh_uji belum ada. Jalankan `python buat_contoh_uji.py` dulu.")
            return
        kunci_semua = json.loads(file_kunci.read_text(encoding="utf-8"))
        nama = st.selectbox("Pilih gambar", list(kunci_semua), key="pilih_contoh")
        info = kunci_semua[nama]
        st.caption(info["keterangan"])
        citra = baca_citra(FOLDER_CONTOH / nama)
        if float(np.median(citra)) > 127:
            st.caption("Latar terang terdeteksi, warna dibalik otomatis.")
            citra = 255 - citra
        tampilkan_hasil(citra, p, info["jumlah"], f"{Path(nama).stem}_hasil.png")
        return

    if sumber == "Gambar dataset":
        kunci_semua = json.loads((FOLDER_DATASET / "ground_truth.json").read_text(encoding="utf-8"))
        daftar = sorted(x.name for x in FOLDER_DATASET.iterdir() if x.suffix.lower() in EKSTENSI)
        nama = st.selectbox("Pilih gambar", daftar)
        tampilkan_hasil(baca_citra(FOLDER_DATASET / nama), p, kunci_semua.get(nama),
                        f"{Path(nama).stem}_hasil.png")
        return

    berkas = st.file_uploader("Gambar PNG / JPG / BMP (latar hitam, objek putih)",
                              type=["png", "jpg", "jpeg", "bmp"])
    if berkas is None:
        st.info("Unggah gambar, misalnya buatan MS Paint. Gambar berlatar putih "
                "akan dibalik warnanya secara otomatis.")
        return

    citra = cv2.imdecode(np.frombuffer(berkas.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if citra is None:
        st.error("File tidak bisa dibaca sebagai gambar.")
        return

    latar_terang = float(np.median(citra)) > 127
    balik = st.checkbox("Balik warna (untuk gambar berlatar putih)", value=latar_terang,
                        key=f"balik_{berkas.file_id}",
                        help="Program mengasumsikan latar hitam dan objek putih.")
    if latar_terang:
        st.caption("Latar gambar terdeteksi terang, sehingga opsi balik warna diaktifkan otomatis.")
    if balik:
        citra = 255 - citra

    kunci = None
    if st.checkbox("Bandingkan dengan jumlah yang seharusnya"):
        kolom = st.columns(len(KELAS))
        kunci = {k: kol.number_input(k, min_value=0, step=1, key=f"gt_{k}")
                 for kol, k in zip(kolom, KELAS)}

    tampilkan_hasil(citra, p, kunci, f"{Path(berkas.name).stem}_hasil.png")


BENTUK = {
    # nama pilihan: kelas yang seharusnya terdeteksi
    "lingkaran": "lingkaran",
    "segitiga": "segitiga",
    "kotak": "kotak",
    "bintang": "bintang",
    "segilima": "segilima",
    "segienam (uji penolakan)": TIDAK_DIKENAL,
    "elips (uji penolakan)": TIDAK_DIKENAL,
}


def gambar_bentuk(bentuk, r, rotasi, rasio, rasio_dalam, ukuran=400):
    img = np.zeros((ukuran, ukuran), dtype=np.uint8)
    c = ukuran // 2
    if bentuk == "lingkaran":
        cv2.circle(img, (c, c), r, 255, -1)
    elif bentuk == "segitiga":
        isi_poligon(img, poligon_beraturan(c, c, r, 3, rotasi))
    elif bentuk == "kotak":
        isi_poligon(img, persegi_panjang(c, c, 1.6 * r, 1.6 * r / rasio, rotasi))
    elif bentuk == "bintang":
        isi_poligon(img, bintang(c, c, r, rotasi, rasio_dalam))
    elif bentuk == "segilima":
        isi_poligon(img, poligon_beraturan(c, c, r, 5, rotasi))
    elif bentuk.startswith("segienam"):
        isi_poligon(img, poligon_beraturan(c, c, r, 6, rotasi))
    elif bentuk.startswith("elips"):
        cv2.ellipse(img, (c, c), (r, max(1, round(r / rasio))), rotasi, 0, 360, 255, -1)
    return img


def tab_buat_bentuk(p):
    st.caption("Buat satu bentuk lalu ubah ukuran, rotasi, noise, atau kompresi JPG "
               "untuk melihat kapan program mulai salah.")
    st.info("Soal A.2 meminta 4 bentuk wajib ditambah **minimal 1 bentuk tambahan** yang dipilih "
            "secara konsisten. Program ini memilih **segilima** sebagai bentuk ke-5, sesuai format "
            "output soal (`...; segilima=0`). Segienam dan elips tidak termasuk kelas program dan "
            "disediakan hanya untuk menguji penolakan: hasil yang benar adalah *tidak dikenal*, "
            "bukan dipaksa masuk ke kelas terdekat (misalnya segienam menjadi lingkaran).")
    kiri, kanan = st.columns([1, 3])
    with kiri:
        bentuk = st.selectbox("Bentuk", list(BENTUK))
        r = st.slider("Jari-jari lingkaran luar r (px)", 3, 150, 80,
                      help="Uji batas menunjukkan r ≥ 10 px selalu benar.")
        rotasi = st.slider("Rotasi (derajat)", 0, 359, 0)
        rasio = 1.0
        if bentuk == "kotak":
            rasio = st.slider("Rasio lebar : tinggi", 1.0, 3.0, 1.0, 0.05, key="rasio_kotak",
                              help=f"Di bawah {p['rasio_persegi']:.2f} dilabeli persegi.")
        elif bentuk.startswith("elips"):
            rasio = st.slider("Rasio lebar : tinggi", 1.3, 3.0, 2.0, 0.05, key="rasio_elips",
                              help="Elips mendekati 1:1 adalah lingkaran, jadi dimulai dari 1,3.")
        rasio_dalam = 0.4
        if bentuk == "bintang":
            rasio_dalam = st.slider("Rasio jari-jari dalam bintang", 0.2, 0.8, 0.4, 0.05,
                                    help="Makin besar, bintang makin 'gemuk' dan soliditas naik.")
        noise = st.slider("Noise garam-merica (%)", 0.0, 5.0, 0.0, 0.1,
                          help="Bintik acak; diuji dengan filter luas minimum.")
        jpg = st.slider("Kualitas JPG (100 = tanpa kompresi)", 5, 100, 100,
                        help="Kompresi lossy menambah piksel abu-abu di tepi objek.")

    citra = gambar_bentuk(bentuk, r, rotasi, rasio, rasio_dalam)
    if noise > 0:
        rng = np.random.default_rng(0)
        acak = rng.random(citra.shape)
        citra[acak < noise / 200] = 0
        citra[acak > 1 - noise / 200] = 255
    if jpg < 100:
        data = cv2.imencode(".jpg", citra, [cv2.IMWRITE_JPEG_QUALITY, jpg])[1]
        citra = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

    with kanan:
        seharusnya = BENTUK[bentuk]
        hasil, _ = deteksi_array(citra, p)
        nama_bentuk = bentuk.split()[0]
        if len(hasil) == 1 and hasil[0]["kelas"] == seharusnya == TIDAK_DIKENAL:
            st.success(f"Benar: {nama_bentuk} bukan salah satu dari 5 kelas program, sehingga "
                       f"ditolak sebagai **{TIDAK_DIKENAL}** dan tidak menambah hitungan kelas mana pun.")
        elif len(hasil) == 1 and hasil[0]["kelas"] == seharusnya:
            st.success(f"Benar: terdeteksi 1 objek **{seharusnya}**.")
        elif len(hasil) == 1:
            st.error(f"Salah: terdeteksi **{hasil[0]['kelas']}**, seharusnya **{seharusnya}**.")
        else:
            st.error(f"Terdeteksi {len(hasil)} objek, seharusnya 1 objek **{seharusnya}**.")
        tampilkan_hasil(citra, p, nama_unduh=f"{bentuk.split()[0]}_r{r}_rot{rotasi}.png")


@st.cache_data(show_spinner=False)
def evaluasi(param_tuple):
    p = dict(param_tuple)
    kunci_semua = json.loads((FOLDER_DATASET / "ground_truth.json").read_text(encoding="utf-8"))
    baris, overlay = [], {}
    total_objek = total_benar = gambar_benar = 0
    for nama, kunci in kunci_semua.items():
        citra = baca_citra(FOLDER_DATASET / nama)
        hasil, jumlah = deteksi_array(citra, p)
        sesuai = all(jumlah[k] == kunci[k] for k in KELAS) and jumlah[TIDAK_DIKENAL] == 0
        gambar_benar += sesuai
        total_objek += sum(kunci.values())
        total_benar += sum(min(jumlah[k], kunci[k]) for k in KELAS)
        baris.append({"Gambar": nama,
                      **{k: f"{jumlah[k]}/{kunci[k]}" for k in KELAS},
                      TIDAK_DIKENAL: jumlah[TIDAK_DIKENAL],
                      "Status": "SESUAI" if sesuai else "TIDAK SESUAI"})
        overlay[nama] = gambar_overlay(citra, hasil)
    return baris, overlay, gambar_benar, len(kunci_semua), total_benar, total_objek


def tab_evaluasi(p):
    baris, overlay, g_benar, g_total, o_benar, o_total = evaluasi(tuple(sorted(p.items())))
    a, b = st.columns(2)
    a.metric("Gambar dengan hasil sesuai", f"{g_benar}/{g_total}", border=True)
    b.metric("Objek terhitung benar", f"{o_benar}/{o_total} ({100 * o_benar / o_total:.1f}%)",
             border=True)
    st.caption("Format sel: terdeteksi/seharusnya. Sama dengan keluaran `python evaluate.py`.")
    st.dataframe(baris, hide_index=True)

    st.subheader("Gambar hasil")
    kolom = st.columns(2)
    for i, (nama, img) in enumerate(overlay.items()):
        kolom[i % 2].image(img, caption=nama, channels="BGR", width="stretch")


@st.cache_data(show_spinner=False)
def uji_ukuran(param_tuple):
    p = dict(param_tuple)
    baris = []
    for r in UKURAN:
        sel = {"r (px)": r}
        for kelas in KELAS:
            benar = 0
            for rot in ROTASI:
                hasil, _ = deteksi_array(gambar_satu(kelas, r, rot), p)
                benar += len(hasil) == 1 and hasil[0]["kelas"] == kelas
            sel[kelas] = f"{benar}/{len(ROTASI)}"
        baris.append(sel)
    return baris


def tab_uji_batas(p):
    st.subheader("A. Akurasi berdasarkan ukuran objek")
    st.caption(f"Setiap sel = jumlah benar dari {len(ROTASI)} sudut rotasi "
               f"({', '.join(map(str, ROTASI))}°). r = jari-jari lingkaran luar; "
               "sisi kotak = 1,6 r. Nilai 0 bisa berarti objek terbuang oleh filter luas minimum.")
    st.dataframe(uji_ukuran(tuple(sorted(p.items()))), hide_index=True)

    st.subheader("B. Kasus di luar asumsi")
    img, nama_kasus = gambar_kasus_khusus()
    st.caption("Isi gambar, kiri ke kanan: " + "; ".join(nama_kasus))
    hasil, _ = deteksi_array(img, p)
    st.image(gambar_overlay(img, hasil), channels="BGR", width="stretch")
    st.markdown(f"Objek terdeteksi: **{len(hasil)}** (seharusnya 5 bentuk fisik). "
                "Dua lingkaran yang bersentuhan terhitung sebagai satu objek.")
    st.dataframe(tabel_fitur(hasil), hide_index=True)


def tab_cara_kerja(p):
    st.markdown(f"""
**Alur sistem**

1. **Binarisasi**: piksel > {p['ambang_biner']} menjadi objek (putih), sisanya latar.2. **Pemisahan objek**: kontur eksternal (`cv2.findContours`); objek dengan luas
   < {p['luas_minimum']} px dibuang sebagai noise.
3. **Ekstraksi fitur**
   - **Verteks (V)**: jumlah titik `approxPolyDP` dengan ε = {p['rasio_epsilon']:.3f} × keliling
   - **Soliditas (S)** = luas ÷ luas convex hull
   - **Sirkularitas (C)** = 4π × luas ÷ keliling²
   - **Rasio aspek (AR)** = √(λ₁/λ₂), eigenvalue matriks kovarians koordinat piksel (KLT)
4. **Klasifikasi berbasis aturan**, dicek berurutan:
""")
    aturan = [
        (f"jika S < {p['soliditas_bintang']:.2f}", "bintang"),
        ("jika V == 3", "segitiga"),
        ("jika V == 4", f"kotak (AR < {p['rasio_persegi']:.2f}: persegi, "
                        "selain itu: persegi panjang)"),
        ("jika V == 5", "segilima"),
        (f"jika V >= {p['verteks_lingkaran']} dan C >= {p['sirkularitas_lingkaran']:.2f} "
         f"dan AR < {p['rasio_lingkaran']:.2f}", "lingkaran"),
        ("selain itu", "tidak dikenal"),
    ]
    st.code("\n".join(f"{syarat:<46} → {kelas}" for syarat, kelas in aturan), language=None)
    st.markdown("5. **Output**: jumlah tiap bentuk dengan format soal dan gambar overlay berlabel.")


# ---------------------------------------------------------------- utama

def main():
    st.set_page_config(page_title="Deteksi Bentuk Geometri 2D", layout="wide")
    st.title("Deteksi Bentuk Geometri 2D")
    st.caption("Klasifikasi berbasis aturan, tanpa machine learning. Kelas: lingkaran, segitiga, "
               "kotak, bintang, segilima. Bentuk lain dilaporkan sebagai *tidak dikenal*.")

    p = panel_parameter()

    tabs = st.tabs(["Uji gambar", "Buat bentuk", "Evaluasi dataset", "Uji batas", "Cara kerja"])
    with tabs[0]:
        tab_uji_gambar(p)
    with tabs[1]:
        tab_buat_bentuk(p)
    with tabs[2]:
        tab_evaluasi(p)
    with tabs[3]:
        tab_uji_batas(p)
    with tabs[4]:
        tab_cara_kerja(p)


main()
