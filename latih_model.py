"""Pelatihan model prediksi harga rumah Kalimantan Barat.

Membaca data listing yang sudah dibersihkan (data/rumah_bersih.csv),
melatih LightGBM dan Random Forest dengan target log(harga),
lalu menyimpan model dan tabel acuan ke model/model.joblib.

Pemakaian:  python latih_model.py
"""
import os
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DIR = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(DIR, "data", "rumah_bersih.csv")
OUT = os.path.join(DIR, "model", "model.joblib")

NUM = ["logLT", "logLB", "KT_f", "KM_f", "lantai_f", "listrik_f", "carport_f",
       "garasi_f", "sertifikat_shm", "logdist", "lat_f", "lon_f", "umur_listing_f"]
CAT = ["kota_g", "kec_g", "furnish_g"]


def siapkan(df):
    """Menyusun kolom fitur dari kolom data mentah yang sudah dibersihkan."""
    X = pd.DataFrame(index=df.index)
    X["logLT"] = np.log(df["LT"])
    X["logLB"] = np.log(df["LB"])
    X["logdist"] = np.log1p(df["dist0_f"])
    for c in ["KT_f", "KM_f", "lantai_f", "listrik_f", "carport_f", "garasi_f",
              "sertifikat_shm", "lat_f", "lon_f", "umur_listing_f"]:
        X[c] = df[c]
    for c in CAT:
        X[c] = df[c].astype(str)
    return X[NUM + CAT]


def buat_model(jenis):
    pre = ColumnTransformer(
        [("num", "passthrough", NUM),
         ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    if jenis == "lgbm":
        est = LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15,
                            min_child_samples=10, subsample=0.8, subsample_freq=1,
                            colsample_bytree=0.8, random_state=42, verbose=-1)
    else:
        est = RandomForestRegressor(n_estimators=400, max_features=0.5,
                                    min_samples_leaf=2, random_state=42, n_jobs=2)
    return Pipeline([("pre", pre), ("est", est)])


def main():
    df = pd.read_csv(DATA, keep_default_na=False)
    for c in ["LT", "LB", "KT_f", "KM_f", "lantai_f", "listrik_f", "carport_f",
              "garasi_f", "sertifikat_shm", "lat_f", "lon_f", "dist0_f",
              "umur_listing_f", "y"]:
        df[c] = pd.to_numeric(df[c])
    X, y = siapkan(df), df["y"].values

    hasil = {}
    for jenis in ["lgbm", "rf"]:
        m = buat_model(jenis)
        pred_cv = cross_val_predict(
            m, X, y, cv=KFold(5, shuffle=True, random_state=42))
        galat = y - pred_cv                      # galat dalam skala log
        hasil[jenis] = {
            "q10": float(np.quantile(galat, 0.10)),
            "q90": float(np.quantile(galat, 0.90)),
            "mape_cv": float(np.mean(np.abs(np.exp(pred_cv) / np.exp(y) - 1)) * 100),
            "medape_cv": float(np.median(np.abs(np.exp(pred_cv) / np.exp(y) - 1)) * 100),
        }
        m.fit(X, y)
        hasil[jenis]["model"] = m

    # nilai acuan per kecamatan (untuk fitur lokasi yang tidak diisi pengguna)
    acuan = (df.groupby(["kota_g", "kec_g"])[["lat_f", "lon_f", "dist0_f"]]
             .median().reset_index())
    kec = {k: sorted(g["kec_g"].unique().tolist())
           for k, g in df.groupby("kota_g")}
    info = {"hasil": hasil, "acuan": acuan, "kecamatan": kec,
            "furnish": sorted(df["furnish_g"].astype(str).unique().tolist()),
            "umur_median": float(df["umur_listing_f"].median()),
            "n_data": int(len(df)),
            "rentang": {"LT": [float(df.LT.min()), float(df.LT.max())],
                        "LB": [float(df.LB.min()), float(df.LB.max())]}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    joblib.dump(info, OUT)
    for j, h in hasil.items():
        print(j, "MAPE CV %.1f%%  MedAPE CV %.1f%%  q10 %.3f q90 %.3f" %
              (h["mape_cv"], h["medape_cv"], h["q10"], h["q90"]))
    print("model disimpan:", OUT)


if __name__ == "__main__":
    main()
