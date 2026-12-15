# Prediksi Harga Rumah Kalimantan Barat

Prototipe aplikasi web untuk memperkirakan harga penawaran rumah di Kalimantan Barat
(terutama Kota Pontianak dan Kubu Raya) dengan LightGBM dan Random Forest.

## Menjalankan
```
pip install -r requirements.txt
python latih_model.py   # opsional, melatih ulang model dari data/rumah_bersih.csv
python app.py           # lalu buka http://localhost:8000
```

## Data dan batasan
- `data/rumah_bersih.csv`: 674 listing rumah dari portal properti setelah pembersihan, hanya kolom yang dipakai model.
- Harga adalah harga penawaran, bukan harga transaksi. Data sangat condong ke Kota Pontianak (515 dari 674).
- Kesalahan relatif validasi silang sekitar 25-36%. Gunakan sebagai gambaran awal, bukan penilaian resmi.
- Penelitian Dosen Pemula, STMIK Pontianak.
