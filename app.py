"""Demo de Streamlit: clasificación de riesgo de ictus (issue #12).

Carga el artefacto final guardado (no reentrena) y usa la misma función
`predecir_paciente()` que la API, así que el resultado es idéntico.

    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# Relative paths (modelos/, reports/) resolve from the repo root, wherever it is launched from
ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from src.prediccion import cargar_artefacto, predecir_paciente
from src.preprocesado import separar_features

RUTA_INFORME = Path("reports/informe_metricas.json")

# Real validation patients (data/splits/splits.npz), chosen for a < 2 min demo
EXAMPLES = {
    "Alto riesgo": {
        "description": "80 años, hipertensión y cardiopatía, glucosa alta. Tuvo un ictus y el modelo lo detecta.",
        "data": {
            "gender": "Male", "age": 80.0, "hypertension": 1, "heart_disease": 1,
            "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
            "avg_glucose_level": 175.29, "bmi": 31.5, "smoking_status": "formerly smoked",
        },
    },
    "Bajo riesgo": {
        "description": "25 años, sin factores de riesgo. No tuvo ictus y el modelo no lo marca.",
        "data": {
            "gender": "Male", "age": 25.0, "hypertension": 0, "heart_disease": 0,
            "ever_married": "No", "work_type": "Govt_job", "Residence_type": "Urban",
            "avg_glucose_level": 75.5, "bmi": 24.6, "smoking_status": "never smoked",
        },
    },
    "Caso que el modelo falla": {
        "description": (
            "59 años, sin hipertensión ni cardiopatía. Tuvo un ictus, pero el modelo no lo detecta: "
            "es el perfil típico de los falsos negativos (notebook 05)."
        ),
        "data": {
            "gender": "Male", "age": 59.0, "hypertension": 0, "heart_disease": 0,
            "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
            "avg_glucose_level": 111.04, "bmi": 32.0, "smoking_status": "formerly smoked",
        },
    },
}

LABELS = {
    "gender": {"Female": "Mujer", "Male": "Hombre"},
    "ever_married": {"Yes": "Sí", "No": "No"},
    "work_type": {
        "Private": "Sector privado", "Self-employed": "Autónomo/a",
        "Govt_job": "Sector público", "children": "Menor (no trabaja)",
    },
    "Residence_type": {"Urban": "Urbana", "Rural": "Rural"},
    "smoking_status": {
        "never smoked": "Nunca ha fumado", "formerly smoked": "Exfumador/a",
        "smokes": "Fuma", "Unknown": "Desconocido",
    },
}

FEATURE_NAMES = {
    "age": "Edad", "hypertension": "Hipertensión", "heart_disease": "Cardiopatía",
    "avg_glucose_level": "Glucosa media", "bmi": "BMI",
}

DEFAULTS = {**EXAMPLES["Bajo riesgo"]["data"], "bmi_unknown": False}


@st.cache_resource
def load_model():
    return cargar_artefacto()


@st.cache_data
def load_report() -> dict | None:
    return json.loads(RUTA_INFORME.read_text(encoding="utf-8")) if RUTA_INFORME.exists() else None


def load_example(name: str) -> None:
    """Fill the form widgets with an example patient."""
    data = EXAMPLES[name]["data"]
    for key, value in data.items():
        if value is not None:
            st.session_state[key] = value
    st.session_state["bmi_unknown"] = data["bmi"] is None
    st.session_state["example"] = name
    st.session_state.pop("result", None)


def readable(feature: str) -> str:
    """'smoking_status_smokes' -> 'Tabaco: Fuma'."""
    if feature in FEATURE_NAMES:
        return FEATURE_NAMES[feature]
    titles = {"gender": "Sexo", "ever_married": "Casado/a alguna vez", "work_type": "Trabajo",
              "Residence_type": "Residencia", "smoking_status": "Tabaco"}
    for col, title in titles.items():
        if feature.startswith(col + "_"):
            value = feature[len(col) + 1:]
            return f"{title}: {LABELS[col].get(value, value)}"
    return feature


def contributions(pipeline, patient: dict) -> pd.DataFrame:
    """Coefficient x standardized value for each feature of this patient (logistic regression)."""
    preprocessor = pipeline.named_steps["preprocesado"]
    model = pipeline.named_steps["modelo"]
    x = preprocessor.transform(separar_features(pd.DataFrame([patient])))[0]
    values = model.coef_[0] * x
    df = pd.DataFrame({"factor": [readable(f) for f in preprocessor.get_feature_names_out()],
                       "contribucion": values})
    df = df[np.abs(df["contribucion"]) > 1e-9]
    return df.reindex(df["contribucion"].abs().sort_values(ascending=False).index).head(6)


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Riesgo de ictus · prototipo", page_icon="🩺", layout="wide")
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

try:
    pipeline, config = load_model()
except FileNotFoundError:
    st.error("No se encuentra el modelo. Ejecuta `python -m src.entrenar_final` y recarga la página.")
    st.stop()

threshold = float(config["umbral"])

st.title("🩺 Clasificación de riesgo de ictus")
st.caption(
    "Prototipo de apoyo al cribado previo a la consulta. **No es un diagnóstico** ni predice "
    "un ictus futuro: el modelo se entrenó con datos retrospectivos (si el paciente *tuvo* un ictus)."
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Sobre el modelo")
    st.markdown(
        f"**{config.get('modelo', 'modelo final')}** · versión {config.get('version', '?')}  \n"
        f"Regresión logística con sobremuestreo de la clase minoritaria. Umbral **{threshold:.2f}**."
    )
    val = config.get("metricas_validacion", {})
    report = load_report()
    test = report["metricas"]["test"] if report else {}
    st.markdown("**Métricas** (clase ictus)")
    st.dataframe(
        pd.DataFrame(
            {"Validación": [val.get("recall"), val.get("precision"), val.get("auc_roc")],
             "Test": [test.get("recall"), test.get("precision"), test.get("auc_roc")]},
            index=["Recall", "Precisión", "AUC-ROC"],
        ).round(3),
        width="stretch",
    )
    st.markdown(
        "**Regla de elección:** en validación, precisión ≥ 0,15 y el mayor recall. "
        "En un cribado, perder un ictus cuesta más que una revisión de más."
    )
    with st.expander("Limitaciones"):
        st.markdown(
            "- Solo ~5 % de pacientes con ictus en el dataset.\n"
            "- Detecta ~2 de cada 3 ictus en test y genera bastantes falsos positivos.\n"
            "- Falla sobre todo en pacientes de mediana edad sin factores de riesgo.\n"
            "- La edad es, de lejos, la variable que más pesa."
        )

# ---------------------------------------------------------------- examples
st.subheader("1 · Casos de ejemplo")
cols = st.columns(len(EXAMPLES))
for col, (name, example) in zip(cols, EXAMPLES.items()):
    with col:
        st.button(name, on_click=load_example, args=(name,), width="stretch",
                  type="primary" if st.session_state.get("example") == name else "secondary")
        st.caption(example["description"])

# ---------------------------------------------------------------- form
st.subheader("2 · Datos del paciente")
with st.form("patient"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("Edad (años)", min_value=0.0, max_value=120.0, step=1.0, key="age")
        st.selectbox("Sexo", ["Female", "Male"], format_func=LABELS["gender"].get, key="gender")
        st.selectbox("Casado/a alguna vez", ["Yes", "No"], format_func=LABELS["ever_married"].get,
                     key="ever_married")
    with c2:
        st.radio("Hipertensión", [0, 1], format_func=lambda v: "Sí" if v else "No",
                 horizontal=True, key="hypertension")
        st.radio("Cardiopatía", [0, 1], format_func=lambda v: "Sí" if v else "No",
                 horizontal=True, key="heart_disease")
        st.number_input("Glucosa media (mg/dL)", min_value=40.0, max_value=300.0, step=1.0,
                        key="avg_glucose_level")
        st.number_input("BMI", min_value=10.0, max_value=100.0, step=0.1, key="bmi")
        st.checkbox("BMI desconocido (lo estima el modelo)", key="bmi_unknown")
    with c3:
        st.selectbox("Tabaco", list(LABELS["smoking_status"]), format_func=LABELS["smoking_status"].get,
                     key="smoking_status")
        st.selectbox("Trabajo", list(LABELS["work_type"]), format_func=LABELS["work_type"].get,
                     key="work_type")
        st.selectbox("Residencia", ["Urban", "Rural"], format_func=LABELS["Residence_type"].get,
                     key="Residence_type")
    submitted = st.form_submit_button("Clasificar paciente", type="primary", width="stretch")

if submitted:
    patient = {k: st.session_state[k] for k in EXAMPLES["Bajo riesgo"]["data"]}
    if st.session_state["bmi_unknown"]:
        patient["bmi"] = None
    st.session_state["result"] = (patient, predecir_paciente(patient))

# ---------------------------------------------------------------- result
if "result" in st.session_state:
    patient, result = st.session_state["result"]
    prob = result["probabilidad"]

    st.subheader("3 · Resultado")
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("Probabilidad estimada", f"{prob:.0%}", help="Salida del modelo, no un riesgo clínico calibrado.")
        st.progress(min(prob, 1.0), text=f"Umbral de decisión: {threshold:.0%}")
    with r2:
        if result["clase"] == 1:
            st.warning(
                "**Prioridad de revisión.** El perfil se parece al de pacientes del dataset que tuvieron "
                "un ictus. Se recomienda que el médico lo revise con prioridad en la consulta."
            )
        else:
            st.info(
                "**Sin prioridad según el modelo.** El perfil se parece más al de pacientes sin ictus. "
                "Esto no descarta el riesgo: el modelo no detecta ~1 de cada 3 casos."
            )
        st.caption(f"Clase predicha: {result['clase']} · modelo versión {result['modelo_version']}")

    with st.expander("¿Qué ha pesado en esta predicción?", expanded=True):
        contrib = contributions(pipeline, patient)
        st.bar_chart(contrib.set_index("factor")["contribucion"], horizontal=True,
                     x_label="contribución (positivo = sube la probabilidad)", y_label="")
        st.caption(
            "Coeficiente del modelo × valor estandarizado del paciente. Es una lectura aproximada: "
            "variables como estado civil o tipo de trabajo reflejan en parte la edad."
        )
