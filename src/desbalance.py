"""Tratamiento del desbalance y ajuste del umbral (issue #7).

Compara tres estrategias sobre **validación** con el mismo pipeline de
preprocesado del issue #3:

1. ``sin_ajuste``: regresión logística normal (referencia).
2. ``class_weight``: ``class_weight="balanced"``.
3. ``sobremuestreo``: duplicar casos positivos solo en train.

Después barre umbrales 0,10–0,90 y aplica la regla de ``docs/evaluacion.md``:
precisión >= 0,30 y mayor recall. Nunca se mira el test aquí.

Uso:

    python -m src.desbalance
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.evaluacion import (
    PRECISION_MINIMA,
    calcular_metricas,
    cargar_splits,
)
from src.preprocesado import (
    RUTA_DATOS,
    SEMILLA,
    construir_preprocesador,
    crear_pipeline,
    preparar_datos,
)

RUTA_RESULTADOS = Path("reports/desbalance_resultados.json")
RUTA_CONFIG = Path("modelos/config.json")
UMBRALES = np.round(np.arange(0.10, 0.91, 0.05), 2)


def sobremuestrear(
    X: pd.DataFrame, y: pd.Series, semilla: int = SEMILLA
) -> tuple[pd.DataFrame, pd.Series]:
    """Sobremuestreo aleatorio simple de la clase minoritaria (solo en train)."""
    cuenta = y.value_counts()
    minoritaria = cuenta.idxmin()
    n_diferencia = cuenta.max() - cuenta.min()

    rng = np.random.default_rng(semilla)
    idx_minoritaria = y[y == minoritaria].index.to_numpy()
    elegidos = rng.choice(idx_minoritaria, size=n_diferencia, replace=True)

    X_res = pd.concat([X, X.loc[elegidos]], ignore_index=True)
    y_res = pd.concat([y, y.loc[elegidos]], ignore_index=True)
    return X_res, y_res


def _nuevo_modelo(clase, **kwargs) -> LogisticRegression:
    return LogisticRegression(max_iter=2000, random_state=SEMILLA, **kwargs)


def entrenar_estrategias(
    X: pd.DataFrame, y: pd.Series, idx_train: np.ndarray
) -> dict[str, object]:
    """Entrena las tres variantes; el preprocesado se ajusta solo con train."""
    X_train, y_train = X.iloc[idx_train], y.iloc[idx_train]

    modelos = {
        "sin_ajuste": crear_pipeline(_nuevo_modelo(LogisticRegression)),
        "class_weight": crear_pipeline(
            _nuevo_modelo(LogisticRegression, class_weight="balanced")
        ),
    }

    X_res, y_res = sobremuestrear(X_train, y_train)
    modelos["sobremuestreo"] = crear_pipeline(_nuevo_modelo(LogisticRegression))
    modelos["sobremuestreo"].fit(X_res, y_res)

    for nombre in ("sin_ajuste", "class_weight"):
        modelos[nombre].fit(X_train, y_train)

    return modelos


def barrer_umbrales(
    modelos: dict[str, object], X_val: pd.DataFrame, y_val: pd.Series
) -> list[dict]:
    """Métricas de validación para cada estrategia y umbral."""
    filas: list[dict] = []
    for nombre, modelo in modelos.items():
        y_prob = modelo.predict_proba(X_val)[:, 1]
        for umbral in UMBRALES:
            metricas = calcular_metricas(
                y_val, y_prob, umbral=float(umbral), nombre=f"{nombre}@{umbral:.2f}"
            )
            metricas["estrategia"] = nombre
            filas.append(metricas)
    return filas


def elegir_configuracion(filas: list[dict]) -> dict:
    """Aplica la regla de ``docs/evaluacion.md`` sin relajarla.

    Solo pueden ganar filas con precisión >= PRECISION_MINIMA. Si ninguna
    cumple, se lanza un error: hay que revisar estrategias/umbrales, no
    cambiar la regla después de ver los resultados.
    """
    resumen = []
    for estrategia in sorted({f["estrategia"] for f in filas}):
        filas_estrategia = [f for f in filas if f["estrategia"] == estrategia]
        candidatas = [
            f for f in filas_estrategia if f["precision"] >= PRECISION_MINIMA
        ]
        if candidatas:
            mejor = dict(max(candidatas, key=lambda f: (f["recall"], f["f1"], f["auc_roc"])))
            mejor["cumple_regla"] = True
        else:
            mejor = dict(max(filas_estrategia, key=lambda f: f["f1"]))
            mejor["cumple_regla"] = False
        resumen.append(mejor)

    candidatos = [f for f in filas if f["precision"] >= PRECISION_MINIMA]
    if not candidatos:
        raise ValueError(
            "Ningún experimento alcanza la precisión mínima exigida. "
            "Revisa las estrategias o amplía el barrido de umbrales; no relajes la regla."
        )
    final = max(candidatos, key=lambda f: (f["recall"], f["f1"], f["auc_roc"]))

    return {
        "version": "1.0.0",
        "semilla": SEMILLA,
        "estrategia": final["estrategia"],
        "umbral": final["umbral"],
        "precision_minima": PRECISION_MINIMA,
        "metrica_principal": "recall",
        "seleccion": final["experimento"],
        "justificacion": (
            f"Se maximiza recall en validación entre los experimentos con precisión >= "
            f"{PRECISION_MINIMA}. Gana {final['experimento']} con recall "
            f"{final['recall']:.3f} y precisión {final['precision']:.3f}. El suelo se fijó "
            "antes de mirar el test (ver docs/evaluacion.md): en cribado, un falso positivo "
            "solo implica revisión médica, mientras que un falso negativo pierde un caso real."
        ),
        "mejores_por_estrategia": resumen,
    }


def main() -> None:
    df = pd.read_csv(RUTA_DATOS)
    X, y = preparar_datos(df)
    idx_train, idx_val, _ = cargar_splits()

    modelos = entrenar_estrategias(X, y, idx_train)
    filas = barrer_umbrales(modelos, X.iloc[idx_val], y.iloc[idx_val])
    config = elegir_configuracion(filas)

    RUTA_RESULTADOS.parent.mkdir(parents=True, exist_ok=True)
    RUTA_RESULTADOS.write_text(json.dumps(filas, indent=2), encoding="utf-8")
    RUTA_CONFIG.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{'estrategia':<15} {'umbral':>6} {'recall':>7} {'precision':>9} {'f1':>6} {'auc':>6} {'regla':>6}")
    for f in config["mejores_por_estrategia"]:
        print(
            f"{f['estrategia']:<15} {f['umbral']:>6.2f} {f['recall']:>7.3f} "
            f"{f['precision']:>9.3f} {f['f1']:>6.3f} {f['auc_roc']:>6.3f} "
            f"{'sí' if f['cumple_regla'] else 'no':>6}"
        )
    print(f"\nElegida: {config['seleccion']} -> {RUTA_CONFIG}")


if __name__ == "__main__":
    main()
