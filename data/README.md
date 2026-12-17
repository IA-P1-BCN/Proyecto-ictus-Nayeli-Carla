# Datos

Este directorio contiene el **Stroke Dataset**, que **no se versiona en Git** (está excluido
por `.gitignore`). Cada persona debe descargarlo y colocarlo aquí antes de entrenar.

## Origen

- Carpeta de descarga: https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2
- Descripción de las columnas: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset

## Archivo esperado

`data/stroke_dataset.csv` ( equivalente a `healthcare-dataset-stroke-data.csv` ).

Columnas: `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`,
`Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`, `stroke` (target).

## Aviso importante

El target indica **si el paciente tuvo un ictus**, no si lo tendrá en el futuro. Es un problema
de clasificación sobre datos retrospectivos: el prototipo no demuestra riesgo futuro.

Además, solo cerca de un 5 % de los registros son positivos. La *accuracy* engaña (un modelo
que siempre dice «no» acierta ~95 %); la métrica principal es el **recall** de la clase positiva,
controlando la precisión.

## Cómo prepararlo

```bash
# 1. Descarga el CSV desde el enlace anterior
# 2. Cópialo aquí:
cp /ruta/de/descarga/healthcare-dataset-stroke-data.csv data/stroke_dataset.csv

# 3. Comprueba que Git no lo ve (debe aparecer como ignorado):
git status --ignored --short data/
```

Los índices de los splits generados en `data/splits/` sí se versionan: son pequeños y permiten
reproducir la evaluación sin necesidad de redistribuir el CSV.
