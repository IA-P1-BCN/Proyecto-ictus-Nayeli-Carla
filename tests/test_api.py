"""Tests de la API con TestClient.

El modelo se carga desde el artefacto versionado en `modelos/`; no se reentrena
ni se lee el CSV completo.
"""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app

PACIENTE_VALIDO = {
    "gender": "Female",
    "age": 67.0,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked",
}


@pytest.fixture(scope="module")
def client():
    # El context manager dispara el lifespan que carga el artefacto.
    with TestClient(app) as prueba:
        yield prueba


def test_health(client):
    respuesta = client.get("/health")
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["status"] == "ok"
    assert cuerpo["modelo_cargado"] is True
    assert cuerpo["modelo_version"] == "1.0.0"


def test_predict_valido(client):
    respuesta = client.post("/predict", json=PACIENTE_VALIDO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()

    assert 0.0 <= cuerpo["probabilidad"] <= 1.0
    assert cuerpo["clase"] in (0, 1)
    config = json.loads(Path("modelos/config.json").read_text(encoding="utf-8"))
    assert cuerpo["umbral"] == config["umbral"]
    assert cuerpo["modelo_version"] == config["version"]


def test_predict_sin_bmi(client):
    paciente = {k: v for k, v in PACIENTE_VALIDO.items() if k != "bmi"}
    respuesta = client.post("/predict", json=paciente)
    assert respuesta.status_code == 200
    assert 0.0 <= respuesta.json()["probabilidad"] <= 1.0


@pytest.mark.parametrize(
    "cuerpo",
    [
        {k: v for k, v in PACIENTE_VALIDO.items() if k != "gender"},  # campo faltante
        {**PACIENTE_VALIDO, "age": "no es un número"},  # tipo incorrecto
        {**PACIENTE_VALIDO, "age": 200},  # fuera de rango
        {**PACIENTE_VALIDO, "work_type": "desconocido"},  # categoría inválida
    ],
)
def test_predict_entrada_invalida(client, cuerpo):
    respuesta = client.post("/predict", json=cuerpo)
    assert respuesta.status_code == 422


def test_raiz_redirige_a_docs(client):
    respuesta = client.get("/", follow_redirects=False)
    assert respuesta.status_code == 307
    assert respuesta.headers["location"] == "/docs"
