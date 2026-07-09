# Pokemon Card Scanner untuk Streaming

Scan kartu Pokemon realtime dari kamera → tampil di overlay OBS (gambar resmi + nama + harga USD/IDR). Recognition 100% offline (pHash matching terhadap database TCGdex).

## Setup (sekali saja)

```
pip install -r requirements.txt
python setup_index.py          # download semua kartu EN (~20rb gambar, bisa >30 menit, resumable)
```

Untuk tes cepat cukup satu set: `python setup_index.py --set swsh3`

## Menjalankan

```
python app.py
```

- **Overlay OBS**: tambah Browser Source → `http://localhost:8710/overlay`, ukuran 1920x1080. Background otomatis transparan.
- **Panel kontrol**: buka `http://localhost:8710/control` di browser (monitor kedua/HP) — ada preview kamera, tombol dismiss, dan kandidat untuk koreksi kalau match salah.

## Cara pakai saat live

Taruh kartu di zona scan (kamera top-down) → stabil ~0.5 detik → muncul di overlay. Angkat kartu → overlay hilang ~1.5 detik kemudian.

## Konfigurasi (atas `app.py`)

- `CAM_INDEX` — ganti kalau kamera yang terbuka salah (0, 1, 2, ...)
- `MATCH_THRESHOLD` — naikkan kalau kartu sering tidak dikenali, turunkan kalau sering salah match
- `STABLE_FRAMES` / `CLEAR_FRAMES` — kecepatan muncul/hilang overlay

## Self-check

`python test_match.py` — simulasi kartu miring + noise, memastikan pipeline deteksi → warp → match benar.
