"""Protocolo de evaluación acordado antes de entrenar.

Reglas (ver ``docs/evaluacion.md``):

* Semilla 42 y split estratificado 60 % train / 20 % validación / 20 % test.
* Métricas fijas: recall, precisión, F1 y AUC-ROC. Principal: **recall**.
* Elección: maximizar recall en validación con precisión >= ``PRECISION_MINIMA``.
* El test se evalúa **una sola vez**, al final, con el modelo ya elegido.

Uso:

    python -m src.evaluacion       # genera data/splits/splits.npz
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.preprocesado import RUTA_DATOS, TARGET, SEMILLA

RUTA_SPLITS = Path("data/splits/splits.npz")
PROPORCION_TRAIN = 0.6
PROPORCION_VAL = 0.2  # el test queda con el 20 % restante
PRECISION_MINIMA = 0.15
METRICAS = ("recall", "precision", "f1", "auc_roc")


def generar_splits(y: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Índices de train / validación / test, estratificados y reproducibles."""
    indices = np.arange(len(y))

    idx_train, idx_resto, y_train, y_resto = train_test_split(
        indices,
        y,
        train_size=PROPORCION_TRAIN,
        stratify=y,
        random_state=SEMILLA,
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_resto,
        y_resto,
        train_size=PROPORCION_VAL / (1 - PROPORCION_TRAIN),
        stratify=y_resto,
        random_state=SEMILLA,
    )
    return idx_train, idx_val, idx_test


def guardar_splits(
    ruta: Path = RUTA_SPLITS, ruta_csv: Path = RUTA_DATOS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Guarda los índices en un NPZ pequeño que sí se versiona."""
    y = pd.read_csv(ruta_csv)[TARGET]
    idx_train, idx_val, idx_test = generar_splits(y)

    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, train=idx_train, val=idx_val, test=idx_test)
    return idx_train, idx_val, idx_test


def cargar_splits(ruta: Path = RUTA_SPLITS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Ejecuta `python -m src.evaluacion`.")
    with np.load(ruta) as datos:
        return datos["train"], datos["val"], datos["test"]


def calcular_metricas(
    y_true, y_prob, umbral: float = 0.5, nombre: str = ""
) -> dict:
    """Métricas idénticas para todos los experimentos.

    ``y_prob`` son probabilidades de la clase positiva; ``umbral`` define la clase.
    """
    y_pred = (np.asarray(y_prob) >= umbral).astype(int)
    y_true = np.asarray(y_true)

    resultado = {
        "experimento": nombre,
        "umbral": float(umbral),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "matriz_confusion": confusion_matrix(y_true, y_pred).tolist(),
    }
    return resultado


def elegir_mejor(resultados: list[dict]) -> str | None:
    """Aplica la regla de elección sobre resultados de **validación**.

    Devuelve el nombre del experimento ganador o ``None`` si ninguno cumple
    la precisión mínima (en ese caso hay que revisar el umbral, no relajar la regla).
    """
    candidatos = [r for r in resultados if r["precision"] >= PRECISION_MINIMA]
    if not candidatos:
        return None
    ganador = max(candidatos, key=lambda r: (r["recall"], r["f1"], r["auc_roc"]))
    return ganador["experimento"]


def evaluar_test(modelo, X_test, y_test, umbral: float, nombre: str = "final") -> dict:
    """Evaluación única del test. Llamar una sola vez, tras elegir el modelo."""
    y_prob = modelo.predict_proba(X_test)[:, 1]
    return calcular_metricas(y_test, y_prob, umbral=umbral, nombre=nombre)


if __name__ == "__main__":
    train, val, test = guardar_splits()
    print(f"Splits guardados en {RUTA_SPLITS}: train={len(train)}, val={len(val)}, test={len(test)}")
