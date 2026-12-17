"""Tests del artefacto final y de `predecir_paciente` (issue #10)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluacion import calcular_metricas, cargar_splits
from src.prediccion import cargar_artefacto, predecir_paciente
from src.preprocesado import FEATURES, RUTA_DATOS, preparar_datos

PACIENTE = {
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


def test_config_completa():
    _, config = cargar_artefacto()
    for clave in ("version", "modelo", "umbral", "features", "metricas_validacion"):
        assert clave in config
    assert config["features"] == FEATURES
    assert 0 < config["umbral"] < 1


def test_predecir_paciente_formato_y_umbral():
    resultado = predecir_paciente(PACIENTE)
    assert set(resultado) == {"probabilidad", "clase", "umbral", "modelo_version"}
    assert 0.0 <= resultado["probabilidad"] <= 1.0
    assert resultado["clase"] == int(resultado["probabilidad"] >= resultado["umbral"])


def test_artefacto_en_proceso_limpio():
    """Se carga y predice en un intérprete nuevo, sin notebooks ni estado previo."""
    codigo = (
        "import json; from src.prediccion import predecir_paciente; "
        f"print(json.dumps(predecir_paciente({PACIENTE!r})))"
    )
    salida = subprocess.run(
        [sys.executable, "-c", codigo], capture_output=True, text=True, check=True
    )
    remoto = json.loads(salida.stdout.strip().splitlines()[-1])
    local = predecir_paciente(PACIENTE)
    assert remoto["probabilidad"] == pytest.approx(local["probabilidad"], abs=1e-12)
    assert remoto["clase"] == local["clase"]


@pytest.mark.skipif(not Path(RUTA_DATOS).exists(), reason="Necesita el CSV en data/")
def test_coincide_con_el_notebook_de_comparativa():
    """`predecir_paciente`, paciente a paciente, reproduce las métricas de validación
    del ganador guardadas por notebooks/05_comparativa.ipynb."""
    decision = json.loads(Path("reports/comparativa_decision.json").read_text())
    esperado = decision["validacion"][decision["ganador"]]

    X, y = preparar_datos(pd.read_csv(RUTA_DATOS))
    _, idx_val, _ = cargar_splits()
    X_val, y_val = X.iloc[idx_val], y.iloc[idx_val]

    resultados = [predecir_paciente(fila) for fila in X_val.to_dict(orient="records")]
    prob = np.array([r["probabilidad"] for r in resultados])
    umbral = resultados[0]["umbral"]

    assert umbral == pytest.approx(decision["umbral"])
    metricas = calcular_metricas(y_val, prob, umbral=umbral)
    for clave in ("recall", "precision", "f1", "auc_roc"):
        assert metricas[clave] == pytest.approx(esperado[clave], abs=1e-9)
    assert metricas["matriz_confusion"] == esperado["matriz_confusion"]
