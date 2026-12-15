# Proyecto Data Science: riesgo de ictus con redes neuronales y MLOps

## Puesta en marcha

Requiere Python 3.12.

```bash
# 1. Clonar y entrar
git clone https://github.com/IA-P1-BCN/Proyecto-ictus-Nayeli-Carla.git
cd Proyecto-ictus-Nayeli-Carla

# 2. Entorno virtual e instalación
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Configuración (opcional pero recomendada)
cp .env.example .env

# 4. Datos: descargar el CSV desde el enlace de la sección "Datos"
#    y dejarlo en data/stroke_dataset.csv (NO se sube a Git).
```

Comandos habituales (se irán añadiendo con cada hito):

```bash
jupyter notebook                       # notebooks de EDA y modelado
mlflow ui --backend-store-uri mlruns   # interfaz de experimentos
uvicorn api.app:app --reload           # API (hito 4)
streamlit run app.py                   # demo (hito 4)
pytest                                 # tests (nivel medio)
python -m src.preprocesado             # ajusta y guarda modelos/preprocesador.joblib
```

## Preprocesado

[`src/preprocesado.py`](src/preprocesado.py) es la única fuente de verdad. Expone:

- `preparar_datos(df)` → `(X, y)`, sin tocar el target ni el `id`.
- `construir_preprocesador()` → imputación de nulos (mediana en numéricas, moda en categóricas),
  escalado y *one-hot*; se devuelve sin ajustar.
- `crear_pipeline(modelo, preprocesador)` → `Pipeline` de sklearn listo para entrenar.
- `guardar_preprocesador()` / `cargar_preprocesador()` → artefacto en `modelos/preprocesador.joblib`.

El artefacto se ajusta **solo con train** (`python -m src.preprocesado`, split 60/20/20 estratificado
y semilla 42). El mismo objeto lo cargan después los experimentos y la API, así que no hay fuga de datos
ni transformaciones distintas entre entrenamiento y predicción.

## Evaluación

El protocolo (semilla 42, split 60/20/20 estratificado, métricas fijas, regla de elección
y evaluación única del test) está en [`docs/evaluacion.md`](docs/evaluacion.md) y se ejecuta
con `python -m src.evaluacion`. Los índices quedan en `data/splits/splits.npz`.

## Desbalance y umbral

`python -m src.desbalance` compara *sin ajuste*, `class_weight` y sobremuestreo, barre umbrales
0,10–0,90 sobre validación y aplica la regla del protocolo. Genera:

- `reports/desbalance_resultados.json`: tabla completa de métricas por estrategia y umbral.
- `modelos/config.json`: estrategia, umbral y justificación del modelo elegido.

El cuaderno [`notebooks/02_desbalance.ipynb`](notebooks/02_desbalance.ipynb) muestra la comparativa.
El resultado final es **sobremuestreo con umbral 0,55** (recall 0,755 / precisión 0,152 en validación).

## MLflow

`python -m src.train` registra cinco experimentos (`baseline_logreg`, `red_base`,
`red_class_weight`, `red_umbral` y `red_regularizada`) con **las mismas métricas**
(recall, precisión, F1, AUC-ROC y accuracy), parámetros explícitos y artefactos
(pipeline, preprocesador y configuración). Todo en local, dentro de `mlruns/` (ignorado por Git).

Para ver la interfaz:

```bash
mlflow ui --backend-store-uri mlruns
# abrir http://127.0.0.1:5000
```

El parámetro `backend` de cada run indica si se usó Keras (`keras`) o el `MLPClassifier`
de scikit-learn (`sklearn-MLP`). Este último se usa automáticamente cuando la librería
nativa de TensorFlow no puede cargarse por restricciones del sistema; las métricas y el
protocolo son idénticos en ambos casos.

## API (FastAPI)

Primero generamos el artefacto y arrancamos la API:

```bash
python -m src.entrenar_final
uvicorn api.app:app --reload
```

La documentación interactiva está en `http://127.0.0.1:8000/docs`. Comprobación rápida:

```bash
curl http://127.0.0.1:8000/health
```

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "age": 67.0,
    "hypertension": 0,
    "heart_disease": 1,
    "ever_married": "Yes",
    "work_type": "Private",
    "Residence_type": "Urban",
    "avg_glucose_level": 228.69,
    "bmi": 36.6,
    "smoking_status": "formerly smoked"
  }'
```

Respuesta: `probabilidad`, `clase` (según el umbral guardado) y `modelo_version`.
`bmi` puede omitirse: el pipeline lo imputa. Los campos inválidos devuelven 422 y, si
falta el artefacto, `/health` devuelve `degraded` y `/predict` un 503.

## Tests

```bash
pytest
```

`tests/test_preprocesado.py` cubre nulos, tipos, forma de salida, determinismo y categorías
no vistas; `tests/test_api.py` comprueba `/health`, `/predict` con un paciente válido,
un paciente sin `bmi` y cuatro entradas inválidas (campo faltante, tipo incorrecto,
valor fuera de rango y categoría desconocida). Usan fixtures pequeñas: no leen el CSV.

## Estructura del repositorio

```
├── data/            # CSV ignorado por Git + índices de splits
├── notebooks/       # EDA y experimentación
├── src/             # preprocesado, entrenamiento, predicción
├── api/             # FastAPI
├── modelos/         # artefactos (pipeline + configuración)
├── tests/           # pytest
├── docs/            # protocolo de evaluación e informe
├── reports/figures/ # gráficos generados
├── requirements.txt
├── .env.example
└── README.md
```

## Flujo de trabajo

- `main`: estado estable.
- `dev`: rama de integración del equipo.
- `feat/issue-N-...`: una rama por issue. Los cambios se revisan antes de integrarse.

Cada commit debe explicar **qué** cambia y por qué. No se suben datos, `mlruns/` ni secretos.

---

## Planteamiento

El hospital F5 ha recogido datos de salud de sus pacientes y sabe cuáles han sufrido un ictus.
Quiere un prototipo que, antes de la consulta con el médico, reciba los datos de un paciente y lo clasifique.
Para darlo por bueno necesita también un informe de su rendimiento.

Un aviso: el dataset dice si cada paciente **tuvo** un ictus, no lo que le pasó después.
Es un ejercicio de clasificación; demostrar un riesgo futuro necesitaría otros datos y otra validación.

**Ojo:** solo un 5 % de los pacientes del dataset ha tenido un ictus. Un modelo que diga siempre «no»
acierta el 95 % de las veces y no sirve para nada. La métrica que importa es el **recall** de la clase
positiva (de los que sí tuvieron un ictus, cuántos detectamos), sin que la precisión se hunda.

## Datos

[Stroke Dataset](https://drive.google.com/drive/folders/1zIB19zr1TDA-iGN_KaxxA5owywWEL3Z2).
La descripción de cada columna está en [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset).
Instrucciones para colocarlo en `data/`, en [data/README.md](data/README.md).

## Cómo se organiza

Se trabaja en equipo.

El proyecto avanza por hitos. Cada uno se apoya en el anterior:

1. Repositorio, tablero Kanban, EDA corto y un baseline con scikit-learn.
2. Una primera red neuronal con Keras, comparada con el baseline.
3. Experimentos registrados en MLflow (al menos cinco).
4. El modelo se puede usar: una API con FastAPI o una app de Streamlit funcionando en local.
5. README e informe completos, y la demo ensayada.

El **nivel esencial es la entrega**. Los niveles medio y avanzado suman, pero solo una vez
que el esencial está terminado.

## Niveles de entrega

### 🟢 Nivel esencial (obligatorio)

- EDA corto: distribución del target, nulos y variables más relacionadas con el ictus.
- Un **baseline con scikit-learn** (por ejemplo, una regresión logística) con sus métricas.
- Una **red neuronal densa con Keras**, comparada con el baseline en una tabla.
- Tratamiento del desbalance (`class_weight`, sobremuestreo o ajuste del umbral), con su justificación.
- Overfitting controlado con validación (curvas de pérdida, EarlyStopping, Dropout). El modelo y el umbral
  se eligen con validación; el test se mira una sola vez. En el informe se da la diferencia entre train y test:
  si supera 5 puntos, es una señal de alarma que hay que explicar, no un número para ajustar mirando el test.
- **MLflow**: al menos cinco experimentos registrados con sus parámetros, sus métricas (siempre las mismas)
  y el paquete del modelo (modelo, preprocesado y configuración). En el README, la regla con la que eligen el modelo final.
- Informe de rendimiento: recall, precisión, F1 y AUC-ROC en test, matriz de confusión y qué variables pesan más.
- El modelo se puede usar: una API con FastAPI **o** una app de Streamlit que pide los datos del paciente
  y devuelve la predicción.
- Repositorio con ramas, commits claros, README y tablero Kanban.

### 🟡 Nivel medio

- Ajuste de hiperparámetros (Optuna, KerasTuner o una búsqueda propia registrada en MLflow).
- Validación cruzada para el baseline.
- Tests unitarios con pytest (preprocesado y endpoint).

### 🟠 Nivel avanzado

- Versión dockerizada de la API.
- Guardar en una base de datos los datos introducidos y las predicciones.
- Despliegue en un servidor público (por ejemplo, Render).

## Estructura sugerida

```
proyecto-ictus/
├── data/                  # el CSV (no se sube a Git si pesa mucho)
├── notebooks/
│   └── 01_eda_y_modelos.ipynb
├── src/
│   ├── preprocesado.py    # una función que recibe un DataFrame y devuelve X listo
│   └── train.py           # entrena, evalúa, guarda el modelo y lo registra en MLflow
├── api/
│   └── app.py             # FastAPI: /health y /predict (o la app de Streamlit)
├── modelos/               # el modelo, el preprocesado y la configuración guardados
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Qué se entrega

- Repositorio en GitHub con el código documentado.
- Informe de resultados (puede ser una sección del README).
- Tablero Kanban actualizado.
- Presentación técnica con demo en vivo.

## Evaluación

Competencia principal: **Optimizar parámetros de IA** (modificar parámetros y componentes de la IA para mejorar su rendimiento).

- Optimización de hiperparámetros.
- Técnicas de regularización (dropout, early stopping, L2).
- Métricas adecuadas al problema (recall, F1, AUC).
- Tratamiento de datos desbalanceados.
- Elección del modelo justificada.
- Visualización de resultados y métricas.

También se valoran: **Aplicar algoritmos de aprendizaje automático**, **Evaluar conjuntos de datos** y,
en el nivel avanzado, **Despliegue de aplicaciones**.

Se evalúa a cada persona: en la presentación, cada miembro del equipo responde preguntas, y se tiene en
cuenta el historial de commits.
