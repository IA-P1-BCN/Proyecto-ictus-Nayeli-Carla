"""API FastAPI para clasificar el riesgo de ictus de un paciente.

Arranque:

    uvicorn api.app:app --reload

Endpoints:

    GET  /health   -> estado del modelo cargado
    POST /predict  -> probabilidad, clase y umbral usado
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.prediccion import cargar_artefacto, predecir_paciente

estado: dict = {"pipeline": None, "config": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el artefacto una sola vez al arrancar, sin reentrenar."""
    try:
        estado["pipeline"], estado["config"] = cargar_artefacto()
    except FileNotFoundError:
        estado["pipeline"], estado["config"] = None, None
    yield


app = FastAPI(
    title="API riesgo de ictus",
    description="Prototipo de clasificación sobre datos retrospectivos. No estima riesgo futuro.",
    version="1.0.0",
    lifespan=lifespan,
)


class Paciente(BaseModel):
    """Campos del Stroke Dataset. `bmi` puede faltar: se imputa en el pipeline."""

    gender: Literal["Male", "Female", "Other"]
    age: float = Field(ge=0, le=120)
    hypertension: int = Field(ge=0, le=1)
    heart_disease: int = Field(ge=0, le=1)
    ever_married: Literal["Yes", "No"]
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
    Residence_type: Literal["Urban", "Rural"]
    avg_glucose_level: float = Field(ge=0)
    bmi: float | None = Field(default=None, ge=0, le=100)
    smoking_status: Literal[
        "formerly smoked", "never smoked", "smokes", "Unknown"
    ]


class Prediccion(BaseModel):
    probabilidad: float
    clase: int
    umbral: float
    modelo_version: str


@app.get("/health")
def health() -> dict:
    cargado = estado["pipeline"] is not None
    return {
        "status": "ok" if cargado else "degraded",
        "modelo_cargado": cargado,
        "modelo_version": estado["config"].get("version") if estado["config"] else None,
    }


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente) -> Prediccion:
    if estado["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Ejecuta `python -m src.entrenar_final` y reinicia la API.",
        )
    try:
        return predecir_paciente(paciente.model_dump())
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Datos de entrada no válidos: {exc}") from exc
    except Exception as exc:  # pragma: no cover - error inesperado del artefacto
        raise HTTPException(status_code=500, detail=f"Error al predecir: {exc}") from exc
