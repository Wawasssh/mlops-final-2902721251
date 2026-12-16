
# import library
import pandas as pd
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# 1. -------LOAD DATA-------

def load_data():

    # Membaca dataset
    df = pd.read_csv("data/ai4i2020.csv")

    # Memilih lima fitur dan target
    features = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    target = "Machine failure"

    df = df[features + [target]]

    # Rename kolom
    df = df.rename(columns={
        "Air temperature [K]": "air_temp_k",
        "Process temperature [K]": "process_temp_k",
        "Rotational speed [rpm]": "rotational_speed_rpm",
        "Torque [Nm]": "torque_nm",
        "Tool wear [min]": "tool_wear_min"
    })

    # Memisahkan fitur dan target
    X = df.drop(columns=["Machine failure"])
    y = df["Machine failure"]

    # Membagi dataset 80:20
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    return X_train, X_test, y_train, y_test

# -------TRAIN MODEL-------

def train_model(X_train, y_train):

    # Menggunakan konfigurasi terbaik dari nomor 1
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42
    )

    # Melatih model
    model.fit(X_train, y_train)

    return model

# -------MAIN PROGRAM-------

if __name__ == "__main__":

    # Load dataset
    X_train, X_test, y_train, y_test = load_data()

    # Training model
    model = train_model(X_train, y_train)

    # Prediksi data testing
    y_pred = model.predict(X_test)

    # Menghitung metrics
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Menyimpan model
    joblib.dump(model, "model.joblib")

    # Menyimpan metrics ke JSON
    metrics = {
        "accuracy": float(accuracy),
        "f1_score": float(f1)
    }

    with open("metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print("Training berhasil!")
    print("Accuracy:", accuracy)
    print("F1-score:", f1)
    print("Model tersimpan sebagai model.joblib")
    print("Metrics tersimpan sebagai metrics.json")
