"""Función única de predicción, usada por la API y la demo.

No depende de los notebooks: carga el pipeline y la configuración guardados
por ``python -m src.entrenar_final``.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.preprocesado import separar_features

RUTA_CONFIG = Path("modelos/config.json")
RUTA_MODELO = Path("modelos/modelo_final.joblib")


def cargar_artefacto() -> tuple[object, dict]:
    """Devuelve (pipeline, configuración). Lanza FileNotFoundError si falta."""
    if not RUTA_MODELO.exists() or not RUTA_CONFIG.exists():
        raise FileNotFoundError(
            "Faltan artefactos del modelo. Ejecuta `python -m src.entrenar_final`."
        )
    return joblib.load(RUTA_MODELO), json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))


def predecir_paciente(datos: dict) -> dict:
    """Predice un paciente. ``datos`` es un dict con los campos del dataset.

    Devuelve probabilidad de ictus, clase a partir del umbral y el umbral usado.
    """
    pipeline, config = cargar_artefacto()
    X = separar_features(pd.DataFrame([datos]))
    probabilidad = float(pipeline.predict_proba(X)[0, 1])
    umbral = float(config["umbral"])
    return {
        "probabilidad": probabilidad,
        "clase": int(probabilidad >= umbral),
        "umbral": umbral,
        "modelo_version": config.get("version", "desconocida"),
    }
