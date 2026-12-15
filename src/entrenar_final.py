"""Genera el artefacto único que consumen la API y la demo.

Aplica la estrategia y el umbral guardados en ``modelos/config.json`` por el
issue #7, entrena solo con train y guarda el pipeline completo en
``modelos/modelo_final.joblib``.

    python -m src.entrenar_final
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.desbalance import sobremuestrear
from src.evaluacion import calcular_metricas, cargar_splits
from src.preprocesado import (
    CATEGORICAS,
    FEATURES,
    NUMERICAS,
    RUTA_DATOS,
    SEMILLA,
    crear_pipeline,
    preparar_datos,
)

RUTA_CONFIG = Path("modelos/config.json")
RUTA_MODELO = Path("modelos/modelo_final.joblib")


def entrenar() -> Path:
    config = json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))
    df = pd.read_csv(RUTA_DATOS)
    X, y = preparar_datos(df)
    idx_train, idx_val, _ = cargar_splits()

    X_train, y_train = X.iloc[idx_train], y.iloc[idx_train]
    modelo = LogisticRegression(max_iter=2000, random_state=SEMILLA)

    if config["estrategia"] == "sobremuestreo":
        X_train, y_train = sobremuestrear(X_train, y_train)
    elif config["estrategia"] == "class_weight":
        modelo = modelo.set_params(class_weight="balanced")

    pipeline = crear_pipeline(modelo)
    pipeline.fit(X_train, y_train)

    RUTA_MODELO.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, RUTA_MODELO)

    y_prob = pipeline.predict_proba(X.iloc[idx_val])[:, 1]
    metricas = calcular_metricas(
        y.iloc[idx_val], y_prob, umbral=config["umbral"], nombre="modelo_final"
    )

    # Everything needed to use the artifact without the notebooks (issue #10)
    config.update(
        {
            "modelo": f"logreg_{config['estrategia']}",
            "artefacto": RUTA_MODELO.name,
            "features": FEATURES,
            "numericas": NUMERICAS,
            "categoricas": CATEGORICAS,
            "entrenado_con": "train (60 %, splits.npz)",
            "metricas_validacion": {
                k: metricas[k] for k in ("recall", "precision", "f1", "auc_roc", "accuracy")
            },
        }
    )
    RUTA_CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Modelo guardado en {RUTA_MODELO}")
    print(
        "Validación -> recall {recall:.3f} | precisión {precision:.3f} | "
        "F1 {f1:.3f} | AUC {auc_roc:.3f}".format(**metricas)
    )
    return RUTA_MODELO


if __name__ == "__main__":
    entrenar()
