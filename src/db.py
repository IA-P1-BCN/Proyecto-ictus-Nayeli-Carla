"""Registro de predicciones en base de datos (issue #14).

Cada llamada a ``POST /predict`` guarda los datos de entrada, la probabilidad, la clase,
el umbral y la versión del modelo. La base de datos se elige con la variable de entorno
``DATABASE_URL``:

* Por defecto, SQLite local: ``sqlite:///predictions.db`` (ignorado por Git).
* En producción, Postgres: ``postgresql://usuario:clave@host/db`` (por ejemplo, el que da Render).

Consultar las últimas predicciones desde la terminal:

    python -m src.db              # últimas 10
    python -m src.db --limite 25
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime, timezone
from functools import lru_cache

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

URL_POR_DEFECTO = "sqlite:///predictions.db"


class Base(DeclarativeBase):
    pass


class Prediccion(Base):
    """Una fila por predicción servida por la API."""

    __tablename__ = "predicciones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    entrada: Mapped[dict] = mapped_column(JSON)
    probabilidad: Mapped[float] = mapped_column(Float)
    clase: Mapped[int] = mapped_column(Integer)
    umbral: Mapped[float] = mapped_column(Float)
    modelo_version: Mapped[str] = mapped_column(String(32))

    def a_dict(self) -> dict:
        return {
            "id": self.id,
            "creado_en": self.creado_en.isoformat(),
            "entrada": self.entrada,
            "probabilidad": self.probabilidad,
            "clase": self.clase,
            "umbral": self.umbral,
            "modelo_version": self.modelo_version,
        }


def url_bd() -> str:
    """URL de la base de datos, normalizada para SQLAlchemy.

    Render y Heroku dan URLs ``postgres://`` o ``postgresql://``; se fuerza el driver
    ``psycopg`` (v3), que es el que instala ``requirements-api.txt``.
    """
    url = os.getenv("DATABASE_URL") or URL_POR_DEFECTO
    for prefijo in ("postgres://", "postgresql://"):
        if url.startswith(prefijo):
            return "postgresql+psycopg://" + url[len(prefijo):]
    return url


@lru_cache(maxsize=4)
def _engine(url: str) -> Engine:
    return create_engine(url, pool_pre_ping=True)


def obtener_engine() -> Engine:
    return _engine(url_bd())


def inicializar_bd() -> None:
    """Crea la tabla si no existe. Es seguro llamarlo varias veces."""
    Base.metadata.create_all(obtener_engine())


def guardar_prediccion(entrada: dict, resultado: dict) -> int:
    """Guarda una predicción y devuelve su id."""
    fila = Prediccion(
        creado_en=datetime.now(timezone.utc),
        entrada=entrada,
        probabilidad=float(resultado["probabilidad"]),
        clase=int(resultado["clase"]),
        umbral=float(resultado["umbral"]),
        modelo_version=str(resultado["modelo_version"]),
    )
    with Session(obtener_engine()) as sesion:
        sesion.add(fila)
        sesion.commit()
        return fila.id


def ultimas_predicciones(limite: int = 10) -> list[dict]:
    """Las ``limite`` predicciones más recientes, de la más nueva a la más antigua."""
    consulta = select(Prediccion).order_by(Prediccion.id.desc()).limit(limite)
    with Session(obtener_engine()) as sesion:
        return [fila.a_dict() for fila in sesion.scalars(consulta)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Últimas predicciones guardadas por la API.")
    parser.add_argument("--limite", type=int, default=10)
    args = parser.parse_args()

    inicializar_bd()
    filas = ultimas_predicciones(args.limite)
    print(f"Base de datos: {url_bd().split('@')[-1]} · {len(filas)} registros\n")
    for f in filas:
        e = f["entrada"]
        print(
            f"#{f['id']:<4} {f['creado_en'][:19]}  prob={f['probabilidad']:.3f}  clase={f['clase']}  "
            f"edad={e.get('age')}  hipertensión={e.get('hypertension')}  glucosa={e.get('avg_glucose_level')}"
        )
    if not filas:
        print("Todavía no hay predicciones. Llama a POST /predict.")
