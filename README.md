# Tugas 1 – Ekstraksi Fitur Geometri dan Pengenalan Pola (Shape Recognition)

| Nama | NIM |
|---|---|
| Ghanif Hadiyana Akbar | 103012300018 |
| Daisaq Hadya Albar | 103012300158 |
| Muhammad Zaini | 103012300313 |

Program untuk **mendeteksi, mengklasifikasikan, dan menghitung** bentuk geometri 2D pada citra biner
(latar hitam, objek putih), menggunakan pengolahan citra klasik berbasis analisis kontur.
**Tanpa machine learning maupun deep learning.**

Kelas yang dikenali: **lingkaran, segitiga, kotak (persegi & persegi panjang), bintang, segilima.**
Bentuk di luar kelas tersebut dilaporkan sebagai *tidak dikenal*.

Contoh output:

```
Hasil Deteksi Bentuk: lingkaran=1; segitiga=1; kotak=1; bintang=1; segilima=1
```

---

## Daftar isi

1. [Struktur folder](#1-struktur-folder)
2. [Persiapan di VS Code](#2-persiapan-di-vs-code)
3. [Cara menjalankan](#3-cara-menjalankan)
4. [Metode](#4-metode)
5. [Hasil pengujian](#5-hasil-pengujian)
6. [Analisis kegagalan dan keterbatasan](#6-analisis-kegagalan-dan-keterbatasan)
7. [Menyesuaikan ambang](#7-menyesuaikan-ambang)

---

## 1. Struktur folder

```
root/
├── app.py                  Aplikasi Streamlit untuk uji langsung di browser
├── main.py                 Program utama (CLI): deteksi + output konsol + overlay
├── generate_dataset.py     Membuat gambar uji dan kunci jawabannya
├── evaluate.py             Membandingkan hasil program dengan kunci jawaban
├── uji_batas.py            Uji ukuran minimum dan kasus di luar asumsi
├── buat_contoh_uji.py      Membuat gambar uji coba tambahan di contoh_uji/
├── requirements.txt        Daftar pustaka Python
├── README.md               Dokumentasi ini
├── .vscode/launch.json     Konfigurasi "Run and Debug" VS Code
│
├── shape_detector/         Modul inti (satu file per langkah)
│   ├── preprocess.py       Langkah 1-2: binarisasi dan pemisahan objek
│   ├── features.py         Langkah 3  : ekstraksi fitur (verteks, soliditas, sirkularitas, KLT)
│   ├── classifier.py       Langkah 4  : klasifikasi berbasis aturan + semua nilai ambang
│   ├── visualize.py        Langkah 5  : overlay kontur dan label
│   └── detector.py         Menggabungkan langkah 1-5
│
├── dataset/                Dataset uji mandiri
│   ├── uji_01.png … uji_05.png
│   ├── uji_06.jpg
│   └── ground_truth.json   Kunci jawaban jumlah tiap bentuk per gambar
│
├── contoh_uji/             Gambar uji coba tambahan (kondisi lebih sulit)
│   ├── contoh_01 … contoh_08
│   └── kunci_jawaban.json  Kunci jawaban + keterangan tiap gambar
│
└── output/                 Dibuat otomatis saat program dijalankan
    ├── uji_XX_hasil.png    Gambar overlay hasil deteksi
    ├── evaluasi.txt        Tabel hasil evaluasi
    ├── uji_batas.txt       Hasil uji batas
    └── kasus_khusus_*.png  Gambar kasus di luar asumsi
```

---

## 2. Persiapan di VS Code

**Kebutuhan:** Python 3.10 atau lebih baru, VS Code dengan ekstensi **Python** (Microsoft).

1. Buka VS Code → **File → Open Folder…** → pilih folder proyek (root).
2. Buka terminal: **Terminal → New Terminal**.
3. Buat dan aktifkan virtual environment:

   **Windows (PowerShell / CMD)**
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS / Linux**
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```

   > Jika PowerShell menolak menjalankan `activate`, jalankan sekali:
   > `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

4. Pasang pustaka:
   ```
   pip install -r requirements.txt
   ```
5. Pilih interpreter: tekan `Ctrl+Shift+P` → **Python: Select Interpreter** → pilih yang berlabel `.venv`.

---

## 3. Cara menjalankan

### Lewat aplikasi Streamlit (paling mudah untuk demo)

```
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Isi aplikasi:

| Tab | Fungsi |
|---|---|
| **Uji gambar** | Pilih gambar dataset, gambar dari `contoh_uji/`, atau unggah gambar sendiri. Ditampilkan citra input, hasil binarisasi, overlay, jumlah tiap bentuk, tabel fitur, dan alasan klasifikasi tiap objek (aturan mana yang terpenuhi). Gambar berlatar putih dibalik warnanya secara otomatis |
| **Buat bentuk** | Buat satu bentuk dan atur ukuran, rotasi, rasio, noise, dan kualitas JPG. Langsung terlihat benar atau salah |
| **Evaluasi dataset** | Sama dengan `python evaluate.py` |
| **Uji batas** | Sama dengan `python uji_batas.py` |
| **Cara kerja** | Alur sistem dan aturan klasifikasi dengan ambang yang sedang aktif |

Semua ambang di bagian 7 bisa diubah lewat slider di panel kiri dan hasilnya langsung dihitung ulang,
tanpa mengubah kode. Tombol **Kembalikan nilai bawaan** mengembalikan nilai dari kode.

### Lewat terminal

| Perintah | Fungsi |
|---|---|
| `python main.py dataset/uji_01.png` | Deteksi satu gambar |
| `python main.py dataset` | Deteksi semua gambar dalam folder |
| `python main.py dataset/uji_01.png --debug` | Tambahkan tabel nilai fitur tiap objek |
| `python main.py dataset/uji_01.png --show` | Tampilkan jendela overlay (tekan tombol apa saja untuk menutup) |
| `python main.py gambar_saya.png --output hasil` | Simpan overlay ke folder lain |
| `python evaluate.py` | Bandingkan hasil dengan kunci jawaban |
| `python uji_batas.py` | Uji ukuran minimum dan kasus di luar asumsi |
| `python generate_dataset.py` | Buat ulang dataset (dataset sudah tersedia, langkah ini opsional) |

Gambar sendiri (misalnya dari MS Paint) bisa langsung diuji, asalkan latar hitam dan objek putih,
dalam format `.png`, `.jpg`, atau `.bmp`. Sesuai soal, setiap objek harus berupa bidang putih yang
terisi penuh (gunakan *Fill* di MS Paint). Bentuk yang hanya digambar garis tepinya berada di luar
asumsi soal (lihat keterbatasan nomor 6).

### Lewat tombol Run and Debug

Buka panel **Run and Debug** (`Ctrl+Shift+D`), pilih salah satu konfigurasi, lalu tekan `F5`:

0. **Aplikasi Streamlit (uji langsung di browser)**
1. **Deteksi semua gambar dataset**
2. **Deteksi file yang sedang dibuka**: buka dulu sebuah gambar di VS Code, lalu jalankan
3. **Evaluasi terhadap kunci jawaban**
4. **Uji batas (analisis kegagalan)**
5. **Buat ulang dataset**

### Contoh output dengan `--debug`

```
[uji_01.png]
Hasil Deteksi Bentuk: lingkaran=1; segitiga=1; kotak=1; bintang=1; segilima=1
   No  Kelas                        V  Soliditas  Sirkularitas  Rasio(KLT)      Luas
    1  lingkaran                    8      0.992         0.895       1.000     15176
    2  segitiga                     3      0.987         0.550       1.001      9472
    3  kotak (persegi)              4      1.000         0.785       1.000     16900
    4  bintang                     10      0.495         0.260       1.001     10595
    5  segilima                     5      0.991         0.781       1.000     17224
Overlay disimpan: ...\output\uji_01_hasil.png
```

Baris `Hasil Deteksi Bentuk: ...` selalu mengikuti format soal. Jika ada objek di luar 5 kelas,
baris tambahan `Objek tidak dikenal: N` dicetak di bawahnya.

---

## 4. Metode

### 4.1 Alur sistem

```
Citra input
   │
   ▼
1. Binarisasi (threshold 127)
   │
   ▼
2. Pemisahan objek (kontur eksternal) + filter luas
   │
   ▼
3. Ekstraksi fitur: verteks, soliditas, sirkularitas, rasio aspek (KLT)
   │
   ▼
4. Klasifikasi berbasis aturan (if-else)
   │
   ▼
5. Output: hitungan di konsol + gambar overlay
```

### 4.2 Pemetaan langkah ke materi kuliah

Prinsip pemilihan: **jika materi kuliah punya metode yang sederhana dan berfungsi, metode itu yang dipakai.
Jika tidak, dipakai cara paling sederhana yang diminta soal.**

| Langkah | Yang dipakai | Materi | Alasan pemilihan |
|---|---|---|---|
| 1. Binarisasi | Threshold tetap 127 | Segmentasi: *Thresholding* | Citra biner hanya punya dua puncak histogram (0 dan 255), sehingga threshold otomatis iteratif pun akan berhenti di sekitar 127. Hasil sama, kode lebih sederhana. Tetap diperlukan karena JPG (lossy) menghasilkan piksel abu-abu di tepi objek |
| 2. Pemisahan objek | `cv2.findContours` + filter luas ≥ 30 px | Segmentasi: prinsip *region-based* | Piksel putih yang terhubung dikelompokkan menjadi satu objek, sekaligus diambil garis batasnya. Region growing manual lebih panjang dan tetap harus dilanjutkan dengan pencarian kontur |
| 3a. Verteks | `cv2.approxPolyDP`, ε = 3% keliling | — (diminta soal) | Fitur paling stabil terhadap ukuran dan rotasi |
| 3b. Soliditas | luas / luas convex hull | — (diminta soal) | Pemisah bintang paling jelas |
| 3c. Sirkularitas | 4π·luas / keliling² | — (diminta soal) | Cara paling mudah dijelaskan untuk mengenali lingkaran |
| 3d. Rasio aspek | **Karhunen-Loeve Transform** | Image Transform: *KLT* | Implementasi langsung dari slide: vektor koordinat → matriks kovarians → eigenvalue. Tahan rotasi |
| 4. Klasifikasi | Aturan if-else | — | Soal melarang ML; materi tidak membahas klasifikasi non-ML |
| 5. Output | `print` + `cv2.putText` | — (diminta soal) | Format sesuai soal bagian A.3 |

**Materi yang tidak dipakai beserta alasannya**

| Materi | Alasan |
|---|---|
| K-means, graph cut | Hanya memisahkan objek dari latar, tidak memisahkan objek satu per satu. Pada citra biner hasilnya sama dengan thresholding |
| Level set | Menghaluskan batas objek, sehingga sudut ikut hilang |
| Gaussian blur (Canny) | Citra sudah bersih; blur justru membulatkan sudut objek kecil |
| Huffman, aritmetik, RLE, DCT, WHT, Haar | Untuk kompresi data, bukan pengenalan bentuk |
| SIFT | Untuk mencocokkan titik antar-gambar (registrasi), bukan klasifikasi bentuk |

### 4.3 Fitur

| Fitur | Rumus | Makna |
|---|---|---|
| **Verteks (V)** | jumlah titik hasil `approxPolyDP(kontur, 0.03 × keliling)` | Jumlah sudut setelah kontur disederhanakan |
| **Soliditas (S)** | luas objek ÷ luas *convex hull* | Seberapa "penuh" objek dibanding bungkus cembungnya. Bintang ±0,5, bentuk cembung ±1 |
| **Sirkularitas (C)** | 4π × luas ÷ keliling² | 1 untuk lingkaran sempurna, makin kecil untuk bentuk bersudut |
| **Rasio aspek (AR)** | √(λ₁/λ₂) dari matriks kovarians koordinat piksel | Perbandingan panjang dan lebar objek pada sumbu utamanya |

**Rasio aspek dengan KLT** (`shape_detector/features.py`, fungsi `rasio_aspek_klt`):

1. Setiap piksel objek menjadi vektor **x** = (x, y).
2. Vektor rata-rata: **m**ₓ = (1/M) Σ **x**ₖ
3. Matriks kovarians: **C**ₓ = (1/M) Σ (**x**ₖ − **m**ₓ)(**x**ₖ − **m**ₓ)ᵀ
4. Eigenvalue **C**ₓ diurutkan λ₁ ≥ λ₂, lalu AR = √(λ₁/λ₂).

Karena eigenvector **C**ₓ mengikuti sumbu utama objek (sifat transformasi uniter: rotasi sumbu koordinat),
nilai AR tidak berubah ketika objek diputar.

**Pemilihan ε = 0,03:** dengan 0,02 segilima kecil terbaca 6 verteks; dengan 0,04 sebagian lingkaran
kecil (r 6–12 px) terbaca 4 verteks sehingga masuk kelas kotak.

### 4.4 Aturan klasifikasi

Dicek berurutan dari atas; aturan pertama yang terpenuhi menentukan kelas.

```
jika S < 0.70                                   → bintang
jika V == 3                                     → segitiga
jika V == 4                                     → kotak (AR < 1.10: persegi, selain itu: persegi panjang)
jika V == 5                                     → segilima
jika V >= 7  dan  C >= 0.75  dan  AR < 1.20     → lingkaran
selain itu                                      → tidak dikenal
```

Alasan urutan dan nilai ambang:

- **Bintang dicek pertama** karena satu-satunya bentuk cekung. Soliditasnya 0,42–0,55, sedangkan bentuk lain
  ≥ 0,85 (nilai terendah: segitiga berukuran kecil). Ambang 0,70 berada di tengah celah tersebut.
- **Segitiga, kotak, segilima** dibedakan dengan jumlah verteks, karena fitur ini paling stabil.
- **Lingkaran** harus memenuhi tiga syarat sekaligus:
  - C ≥ 0,75: lingkaran digital bernilai 0,76–0,91.
  - V ≥ 7: lingkaran tidak bersudut sehingga penyederhanaan kontur menghasilkan banyak titik (8 pada pengujian).
    Syarat ini mencegah segienam (6 verteks) masuk kelas lingkaran.
  - AR < 1,20: mencegah elips/oval (AR ±2) masuk kelas lingkaran.
- **Sirkularitas tidak dipakai sebagai fitur utama** karena nilainya bergantung rotasi. Persegi tegak bernilai 0,785,
  tetapi persegi yang diputar 20–30° turun ke ±0,67, karena tepi miring berbentuk "tangga" piksel sehingga
  kelilingnya terukur lebih panjang.

Semua nilai ambang ada di bagian atas `shape_detector/classifier.py`.

---

## 5. Hasil pengujian

### 5.1 Dataset uji mandiri

Dibuat dengan `generate_dataset.py`. Skrip tersebut juga memeriksa bahwa tidak ada objek yang saling bersentuhan.

| Gambar | Isi | Tujuan |
|---|---|---|
| `uji_01.png` | 5 objek, satu dari setiap kelas | Uji dasar semua kelas |
| `uji_02.png` | 3 segitiga (sama sisi, siku-siku, tumpul), persegi, persegi panjang | Variasi dalam satu kelas |
| `uji_03.png` | 6 objek dengan rotasi berbeda | Ketahanan terhadap rotasi |
| `uji_04.png` | 12 objek: besar, kecil (r 13–18 px), sangat kecil (r 6–8 px) | Variasi ukuran |
| `uji_05.png` | 1 bintang | Kasus satu objek |
| `uji_06.jpg` | Salinan `uji_03` dalam JPG kualitas 25 | Ketahanan terhadap artefak kompresi lossy |

### 5.2 Hasil evaluasi (`python evaluate.py`)

```
Gambar          Ling   Segi3   Kotak    Bint   Segi5 T.dikenal  Status
----------------------------------------------------------------------
uji_01.png       1/1     1/1     1/1     1/1     1/1         0  SESUAI
uji_02.png       0/0     3/3     2/2     0/0     0/0         0  SESUAI
uji_03.png       1/1     1/1     2/2     1/1     1/1         0  SESUAI
uji_04.png       3/3     2/2     3/3     2/2     2/2         0  SESUAI
uji_05.png       0/0     0/0     0/0     1/1     0/0         0  SESUAI
uji_06.jpg       1/1     1/1     2/2     1/1     1/1         0  SESUAI

Format sel: terdeteksi/seharusnya
Gambar dengan hasil sesuai : 6/6
Objek terhitung benar      : 35/35 (100.0%)
```

Gambar overlay tiap hasil tersimpan di `output/uji_XX_hasil.png` dan bisa dipakai sebagai screenshot laporan.

### 5.3 Gambar uji coba tambahan (`contoh_uji/`)

Dibuat dengan `buat_contoh_uji.py` untuk kondisi yang lebih sulit. Dapat dicoba di aplikasi Streamlit
(tab *Uji gambar* → *Contoh uji coba*); hasilnya langsung dibandingkan dengan `kunci_jawaban.json`.

| Gambar | Yang diuji | Hasil |
|---|---|---|
| `contoh_01_campuran.png` | 8 objek; segitiga sama kaki dan sembarang, kotak miring | Sesuai |
| `contoh_02_latar_putih.png` | Latar putih (di luar asumsi soal); dibalik otomatis di aplikasi | Sesuai |
| `contoh_03_gaya_tangan.png` | Sisi tidak lurus, meniru gambar MS Paint | Sesuai |
| `contoh_04_banyak_kecil.png` | 20 objek kecil (r 14–29 px), rotasi acak | Sesuai |
| `contoh_05_penolakan.png` | Segienam, elips, bentuk L harus *tidak dikenal* | Sesuai |
| `contoh_06_noise_jpg.jpg` | Noise garam-merica + JPG kualitas 30 | Sesuai |
| `contoh_07_kosong.png` | Gambar kosong | Sesuai |
| `contoh_08_bersentuhan.png` | Objek menempel (di luar asumsi soal) | **Gagal** (sengaja; lihat 6.3 nomor 2) |

---

## 6. Analisis kegagalan dan keterbatasan

Hasil 100% di atas berlaku untuk dataset yang dirancang sesuai asumsi soal. Batas kemampuan program
diukur dengan `python uji_batas.py`.

### 6.1 Pengaruh ukuran objek

Setiap bentuk diuji pada 6 sudut rotasi per ukuran (r = jari-jari lingkaran luar, sisi kotak = 1,6 r):

```
   r  lingkaran   segitiga      kotak    bintang   segilima
   3        0/6        0/6        0/6        0/6        0/6
   4        0/6        0/6        6/6        0/6        6/6
   5        6/6        4/6        6/6        5/6        6/6
   6        6/6        6/6        6/6        6/6        4/6
   8        6/6        6/6        6/6        6/6        4/6
  10        6/6        6/6        6/6        6/6        6/6
  12        6/6        6/6        6/6        6/6        6/6
  15        6/6        6/6        6/6        6/6        6/6
  20        6/6        6/6        6/6        6/6        6/6
```

- **r ≥ 10 px:** semua bentuk dikenali benar di semua rotasi.
- **r 5–8 px:** mulai gagal. Garis batas objek hanya terdiri dari belasan piksel berbentuk tangga,
  sehingga sudut asli sulit dibedakan dari "gerigi" piksel dan jumlah verteks bisa bertambah atau berkurang.
- **r ≤ 4 px:** sebagian besar objek dibuang oleh filter luas minimum (30 px), karena ukurannya setara dengan noise.

### 6.2 Kasus di luar asumsi

Gambar `output/kasus_khusus_input.png` berisi segienam, elips 2:1, dua lingkaran bersentuhan,
dan segitiga sangat tumpul (sudut ±160°):

| Objek | Hasil | Penjelasan |
|---|---|---|
| Segienam | tidak dikenal | V = 6, tidak masuk aturan mana pun (benar, karena di luar 5 kelas) |
| Elips 2:1 | tidak dikenal | AR = 1,99, ditolak syarat AR < 1,20 (benar) |
| Dua lingkaran bersentuhan | **1 objek, tidak dikenal** | **Gagal.** Piksel keduanya terhubung sehingga dianggap satu region. Jumlah objek berkurang satu |
| Segitiga sangat tumpul | segitiga | Benar. Sudut 160° masih dipertahankan oleh `approxPolyDP` |

### 6.3 Ringkasan keterbatasan

1. **Objek kecil (r < 10 px)** berisiko salah klasifikasi karena keterbatasan resolusi piksel.
2. **Objek bersentuhan** terhitung sebagai satu objek. Soal menjamin objek tidak tumpang tindih, tetapi
   objek yang menempel tetap mungkin terjadi pada gambar buatan tangan. Solusi yang mungkin:
   segmentasi watershed atau erosi morfologi sebelum pencarian kontur.
3. **Ambang ditentukan dari pengukuran** pada bentuk sintetis. Bentuk yang digambar tangan (MS Paint)
   bisa menghasilkan nilai fitur sedikit berbeda; periksa dengan opsi `--debug` (atau bagian *Alasan
   klasifikasi* di aplikasi) dan sesuaikan ambang jika perlu. Contoh: lingkaran yang digambar agak lonjong
   (AR ≥ 1,20) ditolak sebagai *tidak dikenal*.
4. **Kelas terbatas pada 5 bentuk.** Bentuk lain dilaporkan sebagai *tidak dikenal*, bukan dipaksa ke kelas terdekat.
5. **Asumsi polaritas:** program mengasumsikan latar hitam dan objek putih sesuai soal.
   Gambar dengan latar putih perlu dibalik warnanya terlebih dahulu.
6. **Bentuk berupa garis tepi saja (di luar asumsi soal).** Soal menetapkan objek berwarna putih,
   sedangkan bagian dalam bentuk garis tepi berwarna hitam seperti latar, sehingga yang dianggap
   objek adalah garisnya. Jika garis tepinya tertutup rapat, hasilnya tetap benar karena hanya kontur
   eksternal yang dipakai. Jika ada celah walau 1 piksel, kontur mengikuti garis tipisnya; luasnya
   tinggal luas tinta (soliditas ±0,1) sehingga objek terbaca bintang. Solusi yang mungkin: operasi
   morfologi closing sebelum pencarian kontur.

---

## 7. Menyesuaikan ambang

Semua nilai yang bisa diubah ada di bagian atas file masing-masing. Untuk mencoba nilai lain tanpa
mengubah kode, gunakan slider di aplikasi Streamlit.

| File | Konstanta | Nilai | Fungsi |
|---|---|---|---|
| `preprocess.py` | `AMBANG_BINER` | 127 | Ambang binarisasi |
| `preprocess.py` | `LUAS_MINIMUM` | 30 | Objek lebih kecil dianggap noise |
| `features.py` | `RASIO_EPSILON` | 0.03 | Toleransi penyederhanaan kontur |
| `classifier.py` | `AMBANG_SOLIDITAS_BINTANG` | 0.70 | Batas soliditas bintang |
| `classifier.py` | `AMBANG_SIRKULARITAS_LINGKARAN` | 0.75 | Sirkularitas minimum lingkaran |
| `classifier.py` | `VERTEKS_MINIMUM_LINGKARAN` | 7 | Verteks minimum lingkaran |
| `classifier.py` | `AMBANG_RASIO_LINGKARAN` | 1.20 | Rasio aspek maksimum lingkaran |
| `classifier.py` | `AMBANG_RASIO_PERSEGI` | 1.10 | Batas persegi vs persegi panjang |

Cara kalibrasi: jalankan `python main.py <gambar> --debug`, lihat nilai fitur setiap objek,
lalu pastikan setiap ambang berada di antara nilai kelas yang ingin dipisahkan.

Untuk menghindari ambang yang hanya cocok dengan gambar tertentu (*overfitting*), pisahkan gambar untuk
kalibrasi dan gambar untuk pengujian (prinsip *hold-out*).
