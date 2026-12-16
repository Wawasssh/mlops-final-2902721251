
import pandas as pd
import pytest
from train import load_data, train_model
from sklearn.metrics import f1_score

# -------MENYIAPKAN DATA DAN MODEL-------

@pytest.fixture(scope="module")
def setup_model():

    # Memuat dataset
    X_train, X_test, y_train, y_test = load_data()

    # Melatih model
    model = train_model(X_train, y_train)

    # Melakukan prediksi
    y_pred = model.predict(X_test)

    return X_train, X_test, y_train, y_test, model, y_pred


# -------TEST JUMLAH FITUR DAN DATA-------

def test_data_shape(setup_model):

    X_train, X_test, y_train, y_test, model, y_pred = setup_model

    # Memastikan jumlah fitur adalah 5
    assert X_train.shape[1] == 5

    # Memastikan jumlah seluruh data adalah 10.000
    assert len(X_train) + len(X_test) == 10000


# -------TEST TIDAK ADA MISSING VALUES-------

def test_no_missing_values(setup_model):

    X_train, X_test, y_train, y_test, model, y_pred = setup_model

    # Menggabungkan data training dan testing
    X = pd.concat([X_train, X_test])

    y = pd.concat([y_train, y_test])

    # Memastikan tidak ada missing values
    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


# -------TEST PREDICTION LENGTH DAN LABEL-------

def test_prediction(setup_model):

    X_train, X_test, y_train, y_test, model, y_pred = setup_model

    # Memastikan panjang prediksi sama dengan data testing
    assert len(y_pred) == len(X_test)

    # Memastikan prediksi hanya berisi 0 atau 1
    assert set(y_pred).issubset({0, 1})


# -------TEST F1-SCORE (MINIMAL 0.70)-------

def test_f1_score(setup_model):

    X_train, X_test, y_train, y_test, model, y_pred = setup_model

    # Menghitung F1-score
    score = f1_score(y_test, y_pred)

    # Memastikan F1-score minimal 0.70
    assert score >= 0.70
