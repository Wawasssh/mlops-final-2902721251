
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path

# Membuat aplikasi FastAPI
app = FastAPI()

# Memuat model satu kali ketika aplikasi dimulai
MODEL_PATH = Path(__file__).with_name("model.joblib")
model = joblib.load(MODEL_PATH)


# Struktur input JSON untuk lima fitur
class MachineData(BaseModel):
    air_temp_k: float
    process_temp_k: float
    rotational_speed_rpm: float
    torque_nm: float
    tool_wear_min: float


# Endpoint untuk mengecek kesehatan API
@app.get("/health")
def health():
    return {"status": "ok"}


# Endpoint untuk melakukan prediksi
@app.post("/predict")
def predict(data: MachineData):

    # Mengubah input JSON menjadi array
    features = [[
        data.air_temp_k,
        data.process_temp_k,
        data.rotational_speed_rpm,
        data.torque_nm,
        data.tool_wear_min
    ]]

    # Melakukan prediksi
    prediction = int(model.predict(features)[0])

    # Mengambil probabilitas kegagalan mesin
    probabilities = model.predict_proba(features)[0]
    failure_probability = float(
        probabilities[list(model.classes_).index(1)]
    )

    # Mengembalikan hasil prediksi
    return {
        "prediction": prediction,
        "failure_probability": failure_probability
    }
