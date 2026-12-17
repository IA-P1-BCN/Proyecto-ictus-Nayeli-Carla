"""Preprocesado único y reproducible para el proyecto de riesgo de ictus.

Todas las fases (baseline, red neuronal y API) usan estas mismas funciones.
El preprocesador se ajusta **solo con train** para evitar fuga de datos.

Uso:

    python -m src.preprocesado          # ajusta con train y guarda el artefacto

    from src.preprocesado import preparar_datos, crear_pipeline, cargar_preprocesador
    X, y = preparar_datos(df)
    pipeline = crear_pipeline(modelo, preprocesador=cargar_preprocesador())
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "stroke"
SEMILLA = 42

RUTA_DATOS = Path("data/stroke_dataset.csv")
RUTA_PREPROCESADOR = Path("modelos/preprocesador.joblib")

NUMERICAS = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CATEGORICAS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURES = NUMERICAS + CATEGORICAS


def separar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve solo las variables de entrada, sin target ni identificadores.

    Acepta tanto el CSV local (sin `id`) como el formato original de Kaggle
    (con `id`), que es una columna derivada de tiempo y no una variable clínica.
    """
    if TARGET in df.columns:
        df = df.drop(columns=[TARGET])
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    faltan = [c for c in FEATURES if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas esperadas en el DataFrame: {faltan}")

    return df[FEATURES].copy()


def preparar_datos(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X e y. No impute ni escale aquí: eso lo hace el pipeline."""
    if TARGET not in df.columns:
        raise ValueError(f"No existe la columna objetivo '{TARGET}'")
    return separar_features(df), df[TARGET].astype(int)


def construir_preprocesador() -> ColumnTransformer:
    """Imputación + escalado para numéricas; imputación + one-hot para categóricas.

    Se devuelve **sin ajustar**; quien llama debe hacer `.fit(X_train)`.
    """
    numerico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numerico, NUMERICAS),
            ("cat", categorico, CATEGORICAS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def crear_pipeline(
    modelo, preprocesador: ColumnTransformer | None = None
) -> Pipeline:
    """Pipeline completo: preprocesado + estimador."""
    return Pipeline(
        steps=[
            ("preprocesado", preprocesador or construir_preprocesador()),
            ("modelo", modelo),
        ]
    )


def guardar_preprocesador(
    preprocesador: ColumnTransformer, ruta: Path = RUTA_PREPROCESADOR
) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocesador, ruta)
    return ruta


def cargar_preprocesador(ruta: Path = RUTA_PREPROCESADOR) -> ColumnTransformer:
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {ruta}. Ejecuta `python -m src.preprocesado` primero."
        )
    return joblib.load(ruta)


def ajustar_y_guardar_desde_csv(
    ruta_csv: Path = RUTA_DATOS, ruta_salida: Path = RUTA_PREPROCESADOR
) -> Path:
    """Ajusta el preprocesador únicamente con el 60 % de train (estratificado)."""
    df = pd.read_csv(ruta_csv)
    X, y = preparar_datos(df)
    X_train, _, y_train, _ = train_test_split(
        X, y, train_size=0.6, stratify=y, random_state=SEMILLA
    )

    preprocesador = construir_preprocesador()
    preprocesador.fit(X_train, y_train)
    return guardar_preprocesador(preprocesador, ruta_salida)


def _comprobacion_rapida(preprocesador: ColumnTransformer) -> None:
    """Comprobación mínima: transforma un paciente de ejemplo sin fallar."""
    ejemplo = pd.DataFrame(
        [
            {
                "gender": "Female",
                "age": 67.0,
                "hypertension": 0,
                "heart_disease": 1,
                "ever_married": "Yes",
                "work_type": "Private",
                "Residence_type": "Urban",
                "avg_glucose_level": 228.69,
                "bmi": np.nan,
                "smoking_status": "formerly smoked",
            }
        ]
    )
    salida = preprocesador.transform(ejemplo)
    assert salida.shape[0] == 1
    assert np.isfinite(salida).all()
    print(f"Comprobación rápida OK: 1 fila -> {salida.shape[1]} columnas")


if __name__ == "__main__":
    ruta = ajustar_y_guardar_desde_csv()
    print(f"Preprocesador guardado en {ruta}")
    _comprobacion_rapida(cargar_preprocesador(ruta))
