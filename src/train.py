"""Entrenamiento y registro de experimentos en MLflow (issue #9).

Cinco runs comparables, siempre con las mismas métricas y el mismo protocolo
de validación de ``docs/evaluacion.md``:

    python -m src.train

Cada run guarda como artefactos el pipeline (modelo + preprocesado) y la
configuración (umbral, features, versión). ``mlruns/`` está fuera de Git.

Nota sobre el backend: en equipos donde TensorFlow/Keras no puede cargarse
(por ejemplo, restricciones de AppLocker en Windows) se usa ``MLPClassifier``
de scikit-learn y el parámetro ``backend`` lo deja explícito en MLflow. Las
métricas y el protocolo no cambian.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from src.evaluacion import calcular_metricas, cargar_splits
from src.preprocesado import (
    RUTA_DATOS,
    RUTA_PREPROCESADOR,
    SEMILLA,
    crear_pipeline,
    preparar_datos,
)

NOMBRE_EXPERIMENTO = "ictus-riesgo"
RUTA_MLRUNS = "mlruns"
RUTA_CONFIG = Path("modelos/config.json")


def detectar_backend() -> str:
    """Keras si la librería nativa carga; si no, MLP de scikit-learn."""
    try:
        import tensorflow as tf  # noqa: F401

        return "keras"
    except Exception:
        return "sklearn-MLP"


def nuevo_modelo(tipo: str, parametros: dict, backend: str):
    """Construye el estimador según el tipo de run y el backend disponible."""
    if tipo == "baseline":
        return LogisticRegression(max_iter=2000, random_state=SEMILLA)

    if backend == "keras":
        from tensorflow import keras

        capas = []
        for unidades in parametros["capas"]:
            capas.append(keras.layers.Dense(unidades, activation="relu"))
            if parametros.get("dropout"):
                capas.append(keras.layers.Dropout(parametros["dropout"]))
        capas.append(keras.layers.Dense(1, activation="sigmoid"))
        modelo = keras.Sequential(capas)
        modelo.compile(
            optimizer=keras.optimizers.Adam(parametros["learning_rate"]),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        return modelo

    return MLPClassifier(
        hidden_layer_sizes=tuple(parametros["capas"]),
        activation="relu",
        alpha=parametros.get("alpha", 1e-4),
        max_iter=parametros.get("epochs", 300),
        early_stopping=bool(parametros.get("early_stopping", False)),
        random_state=SEMILLA,
    )


def _probabilidades(modelo, X) -> np.ndarray:
    """Interfaz única para modelos sklearn y Keras."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.predict(X, verbose=0).reshape(-1)


def definir_runs(config: dict) -> list[dict]:
    """Cinco configuraciones con nombres estables y parámetros explícitos."""
    base = {"capas": [32, 16], "learning_rate": 0.001, "epochs": 300, "dropout": 0.0}
    return [
        {
            "nombre": "baseline_logreg",
            "tipo": "baseline",
            "parametros": {"capas": [], "learning_rate": 0.0, "epochs": 0, "dropout": 0.0},
            "umbral": 0.5,
            "sample_weight": False,
        },
        {
            "nombre": "red_base",
            "tipo": "red",
            "parametros": dict(base),
            "umbral": 0.5,
            "sample_weight": False,
        },
        {
            "nombre": "red_class_weight",
            "tipo": "red",
            "parametros": dict(base),
            "umbral": 0.5,
            "sample_weight": True,
        },
        {
            "nombre": "red_umbral",
            "tipo": "red",
            "parametros": dict(base),
            "umbral": config["umbral"],
            "sample_weight": True,
        },
        {
            "nombre": "red_regularizada",
            "tipo": "red",
            "parametros": {
                "capas": [64, 32],
                "learning_rate": 0.001,
                "epochs": 300,
                "dropout": 0.3,
                "alpha": 0.01,
                "early_stopping": True,
            },
            "umbral": config["umbral"],
            "sample_weight": True,
        },
    ]


def registrar_run(spec: dict, X_train, y_train, X_val, y_val, backend: str) -> dict:
    """Entrena, evalúa en validación y registra parámetros, métricas y artefactos."""
    parametros = spec["parametros"]
    if backend == "keras":
        from tensorflow import keras

        keras.utils.set_random_seed(SEMILLA)  # same weights init on every run
    modelo = nuevo_modelo(spec["tipo"], parametros, backend)

    pesos = None
    if spec["sample_weight"]:
        pesos = np.where(y_train == 1, len(y_train) / (2 * y_train.sum()),
                         len(y_train) / (2 * (len(y_train) - y_train.sum())))

    with mlflow.start_run(run_name=spec["nombre"]):
        mlflow.set_tags(
            {
                "nivel": "esencial",
                "area": "mlops",
                "backend": backend,
                "estrategia": spec["nombre"],
            }
        )
        mlflow.log_params(
            {
                "modelo": spec["nombre"],
                "backend": backend,
                "capas": str(parametros["capas"]),
                "dropout": parametros.get("dropout", 0.0),
                "learning_rate": parametros.get("learning_rate", 0.0),
                "epochs": parametros.get("epochs", 0),
                "alpha": parametros.get("alpha", 0.0),
                "early_stopping": parametros.get("early_stopping", False),
                "class_weight": spec["sample_weight"],
                "umbral": spec["umbral"],
                "semilla": SEMILLA,
                "split": "60/20/20 estratificado",
            }
        )

        if spec["tipo"] == "baseline" or backend == "sklearn-MLP":
            pipeline = crear_pipeline(modelo)
            fit_params = {}
            if pesos is not None:
                fit_params["modelo__sample_weight"] = pesos
            pipeline.fit(X_train, y_train, **fit_params)
            y_prob = _probabilidades(pipeline, X_val)
            artifacto_modelo = pipeline
        else:
            # Keras: el preprocesado ya está ajustado y guardado por el issue #3.
            from src.preprocesado import cargar_preprocesador

            from tensorflow import keras

            preprocessor = cargar_preprocesador()
            X_train_t = preprocessor.transform(X_train)
            X_val_t = preprocessor.transform(X_val)

            # Keras needs a {class: weight} dict, not the string "balanced"
            class_weight = None
            if spec["sample_weight"]:
                n, n_pos = len(y_train), int(y_train.sum())
                class_weight = {0: n / (2 * (n - n_pos)), 1: n / (2 * n_pos)}

            callbacks = []
            if parametros.get("early_stopping"):
                callbacks.append(
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=20, restore_best_weights=True
                    )
                )
            modelo.fit(
                X_train_t,
                y_train,
                validation_data=(X_val_t, y_val),
                epochs=parametros["epochs"],
                batch_size=32,
                class_weight=class_weight,
                callbacks=callbacks,
                verbose=0,
            )
            y_prob = _probabilidades(modelo, X_val_t).reshape(-1)
            artifacto_modelo = modelo

        metricas = calcular_metricas(
            y_val, y_prob, umbral=spec["umbral"], nombre=spec["nombre"]
        )
        mlflow.log_metrics({k: v for k, v in metricas.items() if isinstance(v, (int, float))})

        with tempfile.TemporaryDirectory() as temporal:
            destino = Path(temporal)
            if hasattr(artifacto_modelo, "save") and backend == "keras":
                artifacto_modelo.save(destino / "modelo.keras")
            else:
                joblib.dump(artifacto_modelo, destino / "modelo.joblib")
            shutil.copy(RUTA_PREPROCESADOR, destino / "preprocesador.joblib")
            config = json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))
            config.update(
                {
                    "run": spec["nombre"],
                    "umbral": spec["umbral"],
                    "backend": backend,
                    "parametros": parametros,
                    "metricas_validacion": metricas,
                }
            )
            (destino / "config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            mlflow.log_artifacts(str(destino))

        run_id = mlflow.active_run().info.run_id
    return {"run_id": run_id, "nombre": spec["nombre"], **metricas}


def main() -> None:
    mlflow.set_tracking_uri(RUTA_MLRUNS)
    mlflow.set_experiment(NOMBRE_EXPERIMENTO)

    backend = detectar_backend()
    config = json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))

    df = pd.read_csv(RUTA_DATOS)
    X, y = preparar_datos(df)
    idx_train, idx_val, _ = cargar_splits()
    X_train, y_train = X.iloc[idx_train], y.iloc[idx_train]
    X_val, y_val = X.iloc[idx_val], y.iloc[idx_val]

    resultados = [
        registrar_run(spec, X_train, y_train, X_val, y_val, backend)
        for spec in definir_runs(config)
    ]

    print(f"Backend usado: {backend}")
    print(f"{'experimento':<20} {'recall':>7} {'precision':>9} {'f1':>6} {'auc':>6}")
    for r in resultados:
        print(
            f"{r['nombre']:<20} {r['recall']:>7.3f} {r['precision']:>9.3f} "
            f"{r['f1']:>6.3f} {r['auc_roc']:>6.3f}"
        )
    print(f"\n{len(resultados)} runs en mlruns/. Ver UI con: mlflow ui --backend-store-uri mlruns")


if __name__ == "__main__":
    main()
