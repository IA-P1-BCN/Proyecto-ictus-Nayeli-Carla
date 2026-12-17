"""Genera las cifras del informe de rendimiento (issue #15).

El test se evalúa **una sola vez**: este script se ejecuta al final, con el modelo
y el umbral ya elegidos en validación. Escribe `reports/informe_metricas.json`.

    python -m src.informe
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.evaluacion import calcular_metricas, cargar_splits
from src.prediccion import cargar_artefacto
from src.preprocesado import RUTA_DATOS, preparar_datos

RUTA_SALIDA = Path("reports/informe_metricas.json")
UMBRAL_REFERENCIA = 0.5


def metricas_por_split(pipeline, X, y, umbral: float) -> dict:
    indices = dict(zip(("train", "validacion", "test"), cargar_splits()))
    salida = {}
    for nombre, idx in indices.items():
        y_prob = pipeline.predict_proba(X.iloc[idx])[:, 1]
        salida[nombre] = calcular_metricas(y.iloc[idx], y_prob, umbral, nombre)
    return salida


def variables_importantes(pipeline, top: int = 10) -> list[dict]:
    """Coeficientes de la regresión logística final (modelo final interpretable)."""
    modelo = pipeline.named_steps["modelo"]
    preprocesador = pipeline.named_steps["preprocesado"]
    nombres = preprocesador.get_feature_names_out()
    coeficientes = np.asarray(modelo.coef_[0])
    orden = np.argsort(-np.abs(coeficientes))[:top]
    return [
        {"variable": str(nombres[i]), "coeficiente": float(coeficientes[i])}
        for i in orden
    ]


def experimentos_mlflow() -> list[dict]:
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("ictus-riesgo")
    cliente = MlflowClient()
    experimento = mlflow.get_experiment_by_name("ictus-riesgo")
    if experimento is None:
        return []
    filas = []
    for run in cliente.search_runs([experimento.experiment_id]):
        filas.append(
            {
                "experimento": run.info.run_name,
                "backend": run.data.params.get("backend"),
                "umbral": float(run.data.params.get("umbral", 0.5)),
                **{
                    clave: float(valor)
                    for clave, valor in run.data.metrics.items()
                    if clave in ("recall", "precision", "f1", "auc_roc", "accuracy")
                },
            }
        )
    return sorted(filas, key=lambda f: f["experimento"])


def main() -> None:
    pipeline, config = cargar_artefacto()
    X, y = preparar_datos(pd.read_csv(RUTA_DATOS))
    umbral = float(config["umbral"])

    por_split = metricas_por_split(pipeline, X, y, umbral)
    tonto = calcular_metricas(
        y.iloc[cargar_splits()[2]], np.zeros(len(cargar_splits()[2])), UMBRAL_REFERENCIA, "tonto"
    )

    informe = {
        "configuracion": config,
        "umbral": umbral,
        "metricas": por_split,
        "modelo_tonto_test": tonto,
        "variables_importantes": variables_importantes(pipeline),
        "comparativa_mlflow": experimentos_mlflow(),
        "diferencia_train_test_recall": abs(
            por_split["train"]["recall"] - por_split["test"]["recall"]
        ),
    }
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    RUTA_SALIDA.write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf-8")

    for nombre, metricas in por_split.items():
        print(
            f"{nombre:<10} recall {metricas['recall']:.3f} | precision "
            f"{metricas['precision']:.3f} | F1 {metricas['f1']:.3f} | "
            f"AUC {metricas['auc_roc']:.3f}"
        )
    print("Matriz de confusión (test):", por_split["test"]["matriz_confusion"])
    print(f"Diferencia recall train/test: {informe['diferencia_train_test_recall']:.3f}")
    print("Variables más importantes:", informe["variables_importantes"][:5])
    print(f"Guardado en {RUTA_SALIDA}")


if __name__ == "__main__":
    main()
