import joblib
import numpy as np
import pandas as pd

paket = joblib.load("model_kualitas_wine.joblib")

def prediksi_wine(data_baru: pd.DataFrame) -> pd.DataFrame:
    d = data_baru.copy()
    # SAMA PERSIS dengan fungsi tambah_fitur() di notebook
    d["rasio_so2_bebas"] = d["free sulfur dioxide"] / d["total sulfur dioxide"]
    d = d[paket["fitur"]]
    proba = paket["pipeline"].predict_proba(d)[:, 1]
    return pd.DataFrame({
        "probabilitas_baik": proba.round(3),
        "prediksi": np.where(proba >= paket["ambang"], "Baik", "Tidak baik"),
    })

if __name__ == "__main__":
    contoh = pd.DataFrame([{
        "fixed acidity": 7.4, "volatile acidity": 0.70, "citric acid": 0.0,
        "residual sugar": 1.9, "chlorides": 0.076, "free sulfur dioxide": 11,
        "total sulfur dioxide": 34, "density": 0.9978, "pH": 3.51,
        "sulphates": 0.56, "alcohol": 9.4, "jenis_wine": "red",
    }])
    print(prediksi_wine(contoh))