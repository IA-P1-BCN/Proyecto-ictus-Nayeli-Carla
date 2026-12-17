"""Configuración común de los tests."""

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def base_datos_temporal(tmp_path_factory):
    """Los tests escriben en una SQLite temporal, nunca en predictions.db del repo."""
    ruta = tmp_path_factory.mktemp("bd") / "test_predictions.db"
    anterior = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = f"sqlite:///{ruta}"
    yield ruta
    if anterior is None:
        os.environ.pop("DATABASE_URL", None)
    else:
        os.environ["DATABASE_URL"] = anterior
