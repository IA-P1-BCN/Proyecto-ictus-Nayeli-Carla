"""API FastAPI para clasificar el riesgo de ictus de un paciente.

Arranque:

    uvicorn api.app:app --reload

Endpoints:

    GET  /              -> redirige a /docs (documentación interactiva)
    GET  /health        -> estado del modelo y de la base de datos
    POST /predict       -> probabilidad, clase y umbral usado (se guarda en la BD)
    GET  /predicciones  -> últimas predicciones guardadas
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src import db
from src.prediccion import cargar_artefacto, predecir_paciente

logger = logging.getLogger("api")
estado: dict = {"pipeline": None, "config": None, "bd": False}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Carga el artefacto una sola vez al arrancar, sin reentrenar."""
    try:
        estado["pipeline"], estado["config"] = cargar_artefacto()
    except FileNotFoundError:
        estado["pipeline"], estado["config"] = None, None
    try:
        db.inicializar_bd()
        estado["bd"] = True
    except Exception:  # the API must keep predicting even without a database
        logger.exception("No se pudo inicializar la base de datos")
        estado["bd"] = False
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
    registro_id: int | None = Field(
        default=None, description="Id en la base de datos; null si no se pudo guardar."
    )


@app.get("/", include_in_schema=False)
def inicio() -> RedirectResponse:
    """La raíz no tiene contenido propio: lleva a la documentación interactiva."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    cargado = estado["pipeline"] is not None
    return {
        "status": "ok" if cargado else "degraded",
        "modelo_cargado": cargado,
        "modelo_version": estado["config"].get("version") if estado["config"] else None,
        "base_datos": "ok" if estado["bd"] else "no disponible",
    }


@app.post("/predict", response_model=Prediccion)
def predict(paciente: Paciente) -> Prediccion:
    if estado["pipeline"] is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Ejecuta `python -m src.entrenar_final` y reinicia la API.",
        )
    entrada = paciente.model_dump()
    try:
        resultado = predecir_paciente(entrada)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=f"Datos de entrada no válidos: {exc}") from exc
    except Exception as exc:  # pragma: no cover - error inesperado del artefacto
        raise HTTPException(status_code=500, detail=f"Error al predecir: {exc}") from exc

    # Saving must never break the prediction: on failure, log it and return registro_id=None
    try:
        resultado["registro_id"] = db.guardar_prediccion(entrada, resultado)
    except Exception:
        logger.exception("No se pudo guardar la predicción en la base de datos")
        resultado["registro_id"] = None
    return resultado


@app.get("/predicciones")
def predicciones(limite: int = Query(default=10, ge=1, le=100)) -> list[dict]:
    """Últimas predicciones guardadas, de la más reciente a la más antigua."""
    try:
        return db.ultimas_predicciones(limite)
    except Exception as exc:
        logger.exception("No se pudo leer la base de datos")
        raise HTTPException(status_code=503, detail="Base de datos no disponible.") from exc
