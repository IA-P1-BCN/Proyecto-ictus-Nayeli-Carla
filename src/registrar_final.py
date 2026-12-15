"""Registra el modelo final en MLflow y lo etiqueta como ``stage=final`` (issue #10).

Usa el artefacto que consume la API (``modelos/modelo_final.joblib`` y
``modelos/config.json``), no reentrena. Debe ejecutarse después de
``python -m src.entrenar_final``:

    python -m src.registrar_final

Resultado en MLflow (experimento ``ictus-riesgo``):

* Un run ``modelo_final`` con tag ``stage=final``, los parámetros de la configuración,
  las métricas de validación y el artefacto (pipeline + configuración).
* El modelo registrado ``ictus-riesgo`` con el alias ``final`` apuntando a esa versión.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

from src.prediccion import RUTA_CONFIG, RUTA_MODELO
from src.train import NOMBRE_EXPERIMENTO, RUTA_MLRUNS

NOMBRE_MODELO_REGISTRADO = "ictus-riesgo"
ALIAS_FINAL = "final"
RUTA_DECISION = Path("reports/comparativa_decision.json")


def registrar() -> str:
    if not RUTA_MODELO.exists() or not RUTA_CONFIG.exists():
        raise FileNotFoundError("Falta el artefacto. Ejecuta `python -m src.entrenar_final`.")

    config = json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))
    pipeline = joblib.load(RUTA_MODELO)

    mlflow.set_tracking_uri(RUTA_MLRUNS)
    mlflow.set_experiment(NOMBRE_EXPERIMENTO)

    with mlflow.start_run(run_name="modelo_final") as run:
        mlflow.set_tags(
            {
                "stage": "final",
                "modelo": config["modelo"],
                "seleccion": config["seleccion"],
                "regla": (
                    f"precision >= {config['precision_minima']} en validacion; "
                    "maximo recall; desempate F1 y AUC-ROC"
                ),
            }
        )
        mlflow.log_params(
            {
                "modelo": config["modelo"],
                "estrategia": config["estrategia"],
                "umbral": config["umbral"],
                "precision_minima": config["precision_minima"],
                "semilla": config["semilla"],
                "version": config["version"],
                "split": "60/20/20 estratificado",
            }
        )
        mlflow.log_metrics(config["metricas_validacion"])

        mlflow.log_artifact(str(RUTA_CONFIG))
        if RUTA_DECISION.exists():
            mlflow.log_artifact(str(RUTA_DECISION))
        info = mlflow.sklearn.log_model(
            pipeline,
            name="modelo",
            registered_model_name=NOMBRE_MODELO_REGISTRADO,
        )

    cliente = MlflowClient()
    cliente.set_registered_model_alias(
        NOMBRE_MODELO_REGISTRADO, ALIAS_FINAL, info.registered_model_version
    )
    print(
        f"Run {run.info.run_id} registrado con stage=final. "
        f"Modelo '{NOMBRE_MODELO_REGISTRADO}' v{info.registered_model_version} "
        f"con alias '{ALIAS_FINAL}'."
    )
    return run.info.run_id


if __name__ == "__main__":
    registrar()
