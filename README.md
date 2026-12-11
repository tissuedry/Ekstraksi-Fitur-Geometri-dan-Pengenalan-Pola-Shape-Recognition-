# Tugas 1 – Shape Recognition

## Cara menjalankan

### 1. Persiapan (sekali saja)

Kebutuhan: Python 3.10 atau lebih baru. Buka terminal di folder proyek, lalu jalankan:

**Windows**
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**macOS / Linux**
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Jika PowerShell menolak menjalankan `activate`, jalankan dulu
`Set-ExecutionPolicy -Scope Process Bypass`.

### 2. Lewat aplikasi Streamlit

```
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Pilih gambar contoh atau unggah gambar sendiri.
Tekan `Ctrl+C` di terminal untuk berhenti.

### 3. Lewat terminal

| Perintah | Fungsi |
|---|---|
| `python main.py dataset` | Deteksi semua gambar dalam folder |
| `python main.py dataset/uji_01.png` | Deteksi satu gambar |
| `python main.py dataset/uji_01.png --debug` | Tambahkan tabel nilai fitur tiap objek |
| `python main.py dataset/uji_01.png --show` | Tampilkan jendela hasil (tekan tombol apa saja untuk menutup) |
| `python main.py gambar_saya.png --output hasil` | Simpan gambar hasil ke folder lain |

Gambar hasil tersimpan di folder `output/`.
