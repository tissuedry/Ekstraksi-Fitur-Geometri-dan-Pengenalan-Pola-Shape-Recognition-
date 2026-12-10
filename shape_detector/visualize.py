"""Langkah 5 (bagian visual): overlay kontur dan label jenis bentuk."""

from pathlib import Path

import cv2

# Warna BGR per kelas
WARNA = {
    "lingkaran": (255, 160, 0),
    "segitiga": (0, 200, 0),
    "kotak": (0, 140, 255),
    "bintang": (0, 220, 255),
    "segilima": (255, 0, 200),
    "tidak dikenal": (0, 0, 255),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX
SKALA = 0.45
TINGGI_BARIS = 16


def _tulis_tengah(img, teks, cx, y, warna):
    """Teks rata tengah pada cx, dengan garis tepi hitam agar terbaca di atas objek putih."""
    (lebar, _), _ = cv2.getTextSize(teks, FONT, SKALA, 1)
    x = max(2, min(cx - lebar // 2, img.shape[1] - lebar - 2))
    cv2.putText(img, teks, (x, y), FONT, SKALA, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, teks, (x, y), FONT, SKALA, warna, 1, cv2.LINE_AA)


def gambar_overlay(citra_gray, hasil):
    """Menggambar kontur berwarna per kelas dan label di bawah setiap objek.

    Label baris 1: "<no>. <kelas>", baris 2 (jika ada): keterangan, misalnya "(persegi)".
    Jika tidak cukup ruang di bawah objek, label diletakkan di atasnya.
    """
    overlay = cv2.cvtColor(citra_gray, cv2.COLOR_GRAY2BGR)
    for obj in hasil:
        warna = WARNA.get(obj["kelas"], (0, 0, 255))
        cv2.drawContours(overlay, [obj["kontur"]], -1, warna, 2)

        baris = [f"{obj['no']}. {obj['kelas']}"]
        if obj["keterangan"]:
            baris.append(f"({obj['keterangan']})")

        x, y, w, h = cv2.boundingRect(obj["kontur"])
        cx = x + w // 2
        y_awal = y + h + TINGGI_BARIS
        if y_awal + TINGGI_BARIS * (len(baris) - 1) > overlay.shape[0] - 4:
            y_awal = y - 6 - TINGGI_BARIS * (len(baris) - 1)

        for i, teks in enumerate(baris):
            _tulis_tengah(overlay, teks, cx, y_awal + i * TINGGI_BARIS, warna)
    return overlay


def simpan_citra(path, citra):
    """Menyimpan citra; aman untuk path Windows dengan karakter non-ASCII."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".png", citra)
    if not ok:
        raise ValueError(f"Gagal menyimpan citra: {path}")
    buffer.tofile(str(path))
