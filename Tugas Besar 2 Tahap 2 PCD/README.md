# Tugas 2 - Real-World Object Detection: Alat Tulis Kantor

Mendeteksi, mengenali, dan menghitung 5 jenis alat tulis pada foto kamera memakai pengolahan
citra klasik dan aturan if-else. **Tanpa machine learning maupun deep learning.**

Kelas: `isi_hekter`, `spidol`, `stabilo`, `clip`, `push_pin`

```
Hasil Deteksi Objek: isi_hekter=1; spidol=1; stabilo=0; clip=1; push_pin=1
```

## Menjalankan

```
cd "Tugas Besar 2 Tahap 2 PCD"
pip install -r requirements.txt
python kalibrasi.py                          # tabel rentang fitur tiap kelas
python main.py dataset/kalibrasi --tahapan   # hasil + gambar 6 langkah
python main.py dataset/testing --debug       # hasil + nilai fitur
python evaluate.py                           # akurasi pada foto testing
streamlit run app.py                         # antarmuka web lokal
```

Semua hasil tersimpan di folder `output/`.

## Struktur

```
Tugas Besar 2 Tahap 2 PCD/
├── main.py               program utama
├── kalibrasi.py          profil fitur dari foto kalibrasi
├── evaluate.py           akurasi pada foto testing
├── app.py                antarmuka web (Streamlit)
├── object_detector/
│   ├── preprocess.py     ukuran, blur, HSV, perkiraan latar
│   ├── segmentation.py   beda latar, Otsu, morfologi, kontur + lubang
│   ├── features.py       ekstraksi fitur
│   ├── classifier.py     aturan if-else dan semua batasnya
│   ├── visualize.py      overlay dan gambar tahapan
│   └── detector.py       menggabungkan semua langkah
├── dataset/
│   ├── kalibrasi/        15 foto (3 per kelas)
│   ├── testing/          10 foto (2 per kelas)
│   └── ground_truth.json isi sebenarnya dari tiap foto testing
└── output/
```

## Alur program

| Langkah | Yang dilakukan | Alasan |
|---|---|---|
| 1. Pra-pemrosesan | Sisi terpanjang 1000 px, Gaussian blur 5x5, ubah ke HSV | Ukuran seragam dan noise berkurang |
| 2. Perkiraan latar | Permukaan kuadrat dicocokkan pada piksel latar, dimulai dari tepi foto | Mengatasi cahaya tidak merata; berlaku untuk karton merah maupun HVS |
| 3. Peta beda | Seberapa beda warna tiap piksel dari latar | Bayangan hanya menggelapkan latar, warnanya tetap sama, jadi tidak ikut terdeteksi |
| 4. Thresholding | Ambang otomatis Otsu per foto | Foto terang dan redup butuh ambang berbeda |
| 5. Morfologi | Opening 3x3, closing 5x5 | Membuang bintik, menambal celah tulisan |
| 6. Pemisahan objek | Kontur luar dan lubangnya; objek < 0,05% luas foto atau menyentuh tepi diabaikan | Clip dikenali dari lubangnya |
| 7. Ekstraksi fitur | Rasio aspek (KLT), soliditas, rasio lubang, dan fitur profil lain | Semua berupa perbandingan, tahan rotasi dan skala |
| 8. Klasifikasi | Aturan if-else | Sesuai larangan ML |

## Tabel kalibrasi (3 foto per kelas)

| Kelas | Rasio aspek | Soliditas | Rasio lubang | Jumlah lubang | Sirkularitas | Extent | Eksentrisitas |
|---|---|---|---|---|---|---|---|
| isi_hekter | **2,74-2,77** | 0,99 | 0 | 0 | 0,58-0,61 | 0,98 | 0,93 |
| spidol | **9,56-10,31** | 0,92-0,95 | 0 | 0 | 0,19-0,23 | 0,84-0,86 | 0,99-1,00 |
| stabilo | **3,50-4,26** | 0,99 | 0 | 0 | 0,48-0,50 | 0,88-0,91 | 0,96-0,97 |
| clip | 3,41-3,45 | 0,98-0,99 | **0,47-0,49** | 2 | 0,56-0,58 | 0,90-0,91 | 0,96 |
| push_pin | 3,16-3,26 | **0,45-0,47** | 0 | 0 | 0,18-0,19 | 0,32-0,33 | 0,95 |

Angka tebal adalah pembeda yang dipakai. Fitur lain ikut diukur sebagai profil, tetapi tidak
dipakai karena tiga fitur ini sudah memisahkan semua kelas.

## Aturan

```
jika rasio lubang > 0.20        -> clip
jika soliditas < 0.70           -> push_pin
jika rasio aspek di luar 2-14   -> tidak dikenal
jika rasio aspek < 3.10         -> isi_hekter
jika rasio aspek < 6.50         -> stabilo
selain itu                      -> spidol
```

Setiap batas ditulis manual, di antara rentang dua kelas. Clip dan push pin dicek lebih dulu
karena rasio aspeknya (3,2-3,4) berdekatan dengan stabilo.

## Keterbatasan

- **Kamera miring.** Batas isi_hekter dan stabilo paling sempit (2,77 dan 3,50). Pada simulasi
  kemiringan 30 derajat, satu foto isi hekter terbaca sebagai stabilo.
- **Objek sewarna latar.** Stabilo merah muda di atas karton merah tidak terpisah dengan benar.
- **Tutup spidol hitam.** Tepinya kurang rapi karena warna piksel yang sangat gelap tidak stabil.
- **Objek bersentuhan** terbaca sebagai satu objek; objek yang terpotong tepi foto diabaikan.

## Foto testing

1. Simpan 10 foto di `dataset/testing/`, misalnya `clip_1.jpg`.
2. Tulis isi sebenarnya di `dataset/ground_truth.json`, misalnya `"clip_2": {"clip": 3, "push_pin": 1}`.
3. Jalankan `python evaluate.py`.

Jangan mengubah batas aturan setelah melihat hasil testing, agar akurasinya jujur.
