"""Tests del preprocesado: nulos, tipos, forma y determinismo.

No necesitan el CSV completo: usan un DataFrame de tres filas.
"""

import numpy as np
import pandas as pd

from src.preprocesado import (
    CATEGORICAS,
    FEATURES,
    NUMERICAS,
    TARGET,
    construir_preprocesador,
    preparar_datos,
    separar_features,
)


def dataframe_pequeno() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": 1,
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
                TARGET: 1,
            },
            {
                "id": 2,
                "gender": "Male",
                "age": 49.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "Yes",
                "work_type": "Self-employed",
                "Residence_type": "Rural",
                "avg_glucose_level": 171.23,
                "bmi": np.nan,  # la imputación ocurre dentro del pipeline
                "smoking_status": "never smoked",
                TARGET: 0,
            },
            {
                "id": 3,
                "gender": "Female",
                "age": 12.0,
                "hypertension": 0,
                "heart_disease": 0,
                "ever_married": "No",
                "work_type": "children",
                "Residence_type": "Urban",
                "avg_glucose_level": 95.0,
                "bmi": 18.2,
                "smoking_status": "Unknown",
                TARGET: 0,
            },
        ]
    )


def test_preparar_datos_separa_target_e_id():
    X, y = preparar_datos(dataframe_pequeno())
    assert list(X.columns) == FEATURES
    assert list(y) == [1, 0, 0]
    assert TARGET not in X.columns
    assert "id" not in X.columns


def test_separar_features_acepta_dataframe_sin_target():
    X = separar_features(dataframe_pequeno())
    assert X.shape == (3, len(FEATURES))
    assert set(NUMERICAS + CATEGORICAS) == set(FEATURES)


def test_imputacion_de_nulos_y_forma_de_salida():
    X, _ = preparar_datos(dataframe_pequeno())
    preprocesador = construir_preprocesador().fit(X)
    salida = preprocesador.transform(X)

    assert salida.shape[0] == 3
    assert salida.shape[1] >= len(NUMERICAS) + len(CATEGORICAS)
    assert np.isfinite(salida).all(), "no debe quedar ningún NaN tras la imputación"


def test_determinismo():
    X, _ = preparar_datos(dataframe_pequeno())
    a = construir_preprocesador().fit(X).transform(X)
    b = construir_preprocesador().fit(X).transform(X)
    np.testing.assert_allclose(a, b)


def test_categoria_no_vista_no_falla():
    X, _ = preparar_datos(dataframe_pequeno())
    preprocesador = construir_preprocesador().fit(X)

    nuevo = X.iloc[[0]].copy()
    nuevo["work_type"] = "categoria-nunca-vista"
    salida = preprocesador.transform(nuevo)
    assert salida.shape[0] == 1
    assert np.isfinite(salida).all()
