"""Tests del registro de predicciones en base de datos (issue #14)."""

import pytest
from fastapi.testclient import TestClient

from api.app import app
from src import db

PACIENTE = {
    "gender": "Male",
    "age": 80.0,
    "hypertension": 1,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 175.29,
    "bmi": 31.5,
    "smoking_status": "formerly smoked",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as prueba:
        yield prueba


def test_health_informa_de_la_bd(client):
    assert client.get("/health").json()["base_datos"] == "ok"


def test_predict_guarda_y_se_puede_consultar(client):
    respuesta = client.post("/predict", json=PACIENTE)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert isinstance(cuerpo["registro_id"], int)

    ultimas = client.get("/predicciones", params={"limite": 5}).json()
    fila = ultimas[0]  # la más reciente primero
    assert fila["id"] == cuerpo["registro_id"]
    assert fila["entrada"] == PACIENTE
    assert fila["probabilidad"] == pytest.approx(cuerpo["probabilidad"])
    assert fila["clase"] == cuerpo["clase"]
    assert fila["umbral"] == cuerpo["umbral"]
    assert fila["modelo_version"] == cuerpo["modelo_version"]


def test_paciente_sin_bmi_se_guarda_como_null(client):
    sin_bmi = {k: v for k, v in PACIENTE.items() if k != "bmi"}
    registro_id = client.post("/predict", json=sin_bmi).json()["registro_id"]
    fila = client.get("/predicciones").json()[0]
    assert fila["id"] == registro_id
    assert fila["entrada"]["bmi"] is None


def test_predict_responde_aunque_falle_el_guardado(client, monkeypatch):
    def falla(*args, **kwargs):
        raise RuntimeError("BD caída")

    monkeypatch.setattr(db, "guardar_prediccion", falla)
    respuesta = client.post("/predict", json=PACIENTE)
    assert respuesta.status_code == 200
    assert respuesta.json()["registro_id"] is None
    assert 0.0 <= respuesta.json()["probabilidad"] <= 1.0


def test_predicciones_limite_fuera_de_rango(client):
    assert client.get("/predicciones", params={"limite": 0}).status_code == 422
    assert client.get("/predicciones", params={"limite": 101}).status_code == 422


@pytest.mark.parametrize(
    "url, esperada",
    [
        ("postgres://u:p@host:5432/bd", "postgresql+psycopg://u:p@host:5432/bd"),
        ("postgresql://u:p@host/bd", "postgresql+psycopg://u:p@host/bd"),
        ("sqlite:///otra.db", "sqlite:///otra.db"),
    ],
)
def test_url_bd_normaliza_postgres(monkeypatch, url, esperada):
    monkeypatch.setenv("DATABASE_URL", url)
    assert db.url_bd() == esperada
