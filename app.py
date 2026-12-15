"""Aplikasi Prediksi Harga Rumah Kalimantan Barat Berbasis Machine Learning.

Aplikasi web sederhana: pengguna mengisi karakteristik rumah, aplikasi
menampilkan estimasi harga dari dua model (LightGBM dan Random Forest),
rentang kemungkinan, dan rata-rata keduanya.

Pemakaian:  python latih_model.py   (sekali, membuat model/model.joblib)
            python app.py           (lalu buka http://localhost:8000)
"""
import html
import os
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer

import joblib
import numpy as np
import pandas as pd

from latih_model import CAT, NUM, siapkan  # noqa: F401  (siapkan dipakai di bawah)

DIR = os.path.dirname(os.path.abspath(__file__))
INFO = joblib.load(os.path.join(DIR, "model", "model.joblib"))
NAMA = {"lgbm": "LightGBM", "rf": "Random Forest"}


def rupiah(x):
    """Format angka ke Rupiah, misalnya 1.250.000.000 menjadi 'Rp 1,25 miliar'."""
    if x >= 1e9:
        return "Rp %s miliar" % ("%.2f" % (x / 1e9)).replace(".", ",")
    return "Rp %s juta" % ("%.0f" % (x / 1e6))


def prediksi(f):
    """Menghitung estimasi harga dari isian formulir f (dict berisi string)."""
    kota, kec = f["kota"], f["kecamatan"]
    ac = INFO["acuan"]
    baris = ac[(ac.kota_g == kota) & (ac.kec_g == kec)]
    if baris.empty:                       # kecamatan tidak dikenal: pakai kota
        baris = ac[ac.kota_g == kota]
    lat, lon, dist = baris[["lat_f", "lon_f", "dist0_f"]].median()
    d = pd.DataFrame([{
        "LT": float(f["lt"]), "LB": float(f["lb"]),
        "KT_f": float(f["kt"]), "KM_f": float(f["km"]),
        "lantai_f": float(f["lantai"]), "listrik_f": float(f["listrik"]),
        "carport_f": float(f["carport"]), "garasi_f": float(f["garasi"]),
        "sertifikat_shm": 1 if f["shm"] == "ya" else 0,
        "dist0_f": dist, "lat_f": lat, "lon_f": lon,
        "umur_listing_f": INFO["umur_median"],
        "kota_g": kota, "kec_g": kec, "furnish_g": f["furnish"]}])
    X = siapkan(d)
    hasil = {}
    for j, h in INFO["hasil"].items():
        log_p = float(h["model"].predict(X)[0])
        hasil[j] = (np.exp(log_p), np.exp(log_p + h["q10"]), np.exp(log_p + h["q90"]))
    return hasil


def opsi(nilai, pilih):
    return "".join('<option%s>%s</option>' % (" selected" if v == pilih else "", html.escape(v))
                   for v in nilai)


def halaman(f=None, hasil=None, galat=None):
    f = f or {"kota": "Pontianak", "kecamatan": "Pontianak Selatan", "lt": "150",
              "lb": "100", "kt": "3", "km": "2", "lantai": "1", "listrik": "2200",
              "carport": "1", "garasi": "0", "shm": "ya", "furnish": "Unfurnished"}
    kota_opsi = sorted(INFO["kecamatan"])
    kec_opsi = INFO["kecamatan"].get(f["kota"], [])
    kec_semua = {k: v for k, v in INFO["kecamatan"].items()}
    out = ["""<!doctype html><html lang="id"><head><meta charset="utf-8">
<title>Prediksi Harga Rumah Kalimantan Barat</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{font-family:Arial,Helvetica,sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#1f2933}
h1{font-size:22px;margin-bottom:4px} .sub{color:#52606d;margin-top:0}
form{display:grid;grid-template-columns:1fr 1fr;gap:12px 20px;background:#f5f7fa;padding:16px;border-radius:8px}
label{display:flex;flex-direction:column;font-size:13px;font-weight:bold;gap:4px}
input,select{padding:7px;font-size:14px;border:1px solid #cbd2d9;border-radius:4px}
button{grid-column:1/-1;padding:10px;font-size:15px;background:#1f5fa8;color:#fff;border:0;border-radius:4px;cursor:pointer}
table{border-collapse:collapse;width:100%;margin-top:16px} td,th{border:1px solid #cbd2d9;padding:8px;text-align:left}
th{background:#e4e7eb} .besar{font-size:26px;font-weight:bold;color:#1f5fa8;margin:16px 0 0}
.catatan{font-size:12px;color:#52606d;margin-top:18px;border-top:1px solid #cbd2d9;padding-top:10px}
.err{color:#b42318;font-weight:bold}
</style></head><body>
<h1>Prediksi Harga Rumah Kalimantan Barat</h1>
<p class="sub">Estimasi harga penawaran rumah dari model machine learning (LightGBM dan Random Forest).</p>
<form method="post">"""]
    out.append('<label>Kota<select name="kota" id="kota">%s</select></label>' % opsi(kota_opsi, f["kota"]))
    out.append('<label>Kecamatan<select name="kecamatan" id="kec">%s</select></label>' % opsi(kec_opsi, f["kecamatan"]))
    for nama, kunci, lo, hi in [("Luas tanah (m²)", "lt", 20, 2000), ("Luas bangunan (m²)", "lb", 20, 1500),
                                ("Kamar tidur", "kt", 1, 12), ("Kamar mandi", "km", 1, 12),
                                ("Jumlah lantai", "lantai", 1, 4), ("Daya listrik (VA)", "listrik", 450, 33000),
                                ("Carport (unit)", "carport", 0, 6), ("Garasi (unit)", "garasi", 0, 6)]:
        out.append('<label>%s<input type="number" name="%s" min="%d" max="%d" value="%s" required></label>'
                   % (nama, kunci, lo, hi, html.escape(f[kunci])))
    out.append('<label>Sertifikat SHM<select name="shm">%s</select></label>' % opsi(["ya", "tidak"], f["shm"]))
    out.append('<label>Furnitur<select name="furnish">%s</select></label>' % opsi(INFO["furnish"], f["furnish"]))
    out.append('<button type="submit">Hitung estimasi</button></form>')
    if galat:
        out.append('<p class="err">%s</p>' % html.escape(galat))
    if hasil:
        rata = np.mean([v[0] for v in hasil.values()])
        out.append('<p class="besar">%s</p><div>Rata-rata kedua model</div>' % rupiah(rata))
        out.append("<table><tr><th>Model</th><th>Estimasi</th><th>Rentang 80%</th></tr>")
        for j, (p, lo, hi) in hasil.items():
            out.append("<tr><td>%s</td><td>%s</td><td>%s – %s</td></tr>" % (NAMA[j], rupiah(p), rupiah(lo), rupiah(hi)))
        out.append("</table>")
    out.append('<p class="catatan">Estimasi dibuat dari %d listing rumah di portal properti (harga penawaran, '
               'bukan harga transaksi), sebagian besar di Kota Pontianak dan Kubu Raya. Kesalahan relatif '
               'tipikal sekitar %.0f–%.0f%%. Gunakan hanya sebagai gambaran awal, bukan penilaian resmi.</p>'
               % (INFO["n_data"], INFO["hasil"]["lgbm"]["medape_cv"], INFO["hasil"]["lgbm"]["mape_cv"]))
    out.append("<script>const K=%s;const kt=document.getElementById('kota'),kc=document.getElementById('kec');"
               "kt.onchange=()=>{kc.innerHTML=K[kt.value].map(x=>'<option>'+x+'</option>').join('')};</script>"
               % str(kec_semua).replace("'", '"'))
    out.append("</body></html>")
    return "".join(out)


class Penangan(BaseHTTPRequestHandler):
    def _kirim(self, isi):
        b = isi.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._kirim(halaman())

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        f = {k: v[0] for k, v in urllib.parse.parse_qs(self.rfile.read(n).decode("utf-8")).items()}
        try:
            for k in ("lt", "lb", "kt", "km", "lantai", "listrik", "carport", "garasi"):
                if float(f[k]) <= 0 and k not in ("carport", "garasi"):
                    raise ValueError
            self._kirim(halaman(f, prediksi(f)))
        except (ValueError, KeyError):
            self._kirim(halaman(f, galat="Isian tidak valid. Periksa angka yang dimasukkan."))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print("Buka http://localhost:%d" % port)
    HTTPServer(("0.0.0.0", port), Penangan).serve_forever()
