# Imagen ligera: solo código, artefactos y dependencias de la API.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY api/ ./api/
COPY src/ ./src/
COPY modelos/ ./modelos/

# Local: puerto 8000. Render inyecta su propio puerto en la variable PORT (10000 por defecto).
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=3).read()" || exit 1

# Forma shell para que se expanda ${PORT}; exec hace que uvicorn reciba las señales de parada.
CMD exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT}
