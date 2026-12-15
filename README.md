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

## Docker

La imagen instala solo `requirements-api.txt` (sin TensorFlow, MLflow ni notebooks) y copia
únicamente `api/`, `src/` y `modelos/`. El CSV y `mlruns/` quedan fuera con `.dockerignore`.

```bash
docker build -t ictus-api .
docker run -p 8000:8000 ictus-api

# Con compose:
docker compose up --build
```

Verificación dentro del contenedor:

```bash
curl http://127.0.0.1:8000/health
docker ps                    # el estado debe ser healthy
```

El `HEALTHCHECK` del `Dockerfile` llama a `/health` cada 30 s. Si el daemon de Docker no
está arrancado en tu equipo, no se puede ejecutar `docker build`; en ese caso la demo local
con `uvicorn` sigue funcionando igual.

## Tests

```bash
pytest
```

`tests/test_preprocesado.py` cubre nulos, tipos, forma de salida, determinismo y categorías
no vistas; `tests/test_api.py` comprueba `/health`, `/predict` con un paciente válido,
un paciente sin `bmi` y cuatro entradas inválidas (campo faltante, tipo incorrecto,
valor fuera de rango y categoría desconocida). Usan fixtures pequeñas: no leen el CSV.

## Informe de rendimiento

Modelo final: pipeline de preprocesado + regresión logística, entrenado con sobremuestreo
solo en train y **umbral 0,55** elegido en validación. El test se evaluó **una sola vez**,
después de fijar modelo y umbral. Cifras completas en [`reports/informe_metricas.json`](reports/informe_metricas.json).

### Resultado en test

| Métrica | Valor |
| --- | --- |
| Recall (clase positiva) | **0,660** (33 de 50 ictus detectados) |
| Precisión | 0,138 |
| F1 | 0,228 |
| AUC-ROC | 0,808 |
| Accuracy | 0,775 (informativa: el modelo tonto da ~0,95 con recall 0) |

Matriz de confusión en test:

|  | Predice 0 | Predice 1 |
| --- | --- | --- |
| Real 0 | 740 (TN) | 207 (FP) |
| Real 1 | 17 (FN) | 33 (TP) |

Se detectan 33 de los 50 casos reales, con 17 falsos negativos. Como el coste de perder
un caso es alto, se prefiere ese nivel de falsos positivos (revisión médica) antes que
bajar el recall.

### TRAIN / VALIDACIÓN / TEST

| Split | Recall | Precisión | F1 | AUC-ROC |
| --- | --- | --- | --- | --- |
| Train | 0,799 | 0,155 | 0,260 | 0,849 |
| Validación | 0,755 | 0,152 | 0,253 | 0,860 |
| Test | 0,660 | 0,138 | 0,228 | 0,808 |

La diferencia de recall train/test es **0,139 (13,9 puntos)**, por encima del aviso de
5 puntos del briefing. Es una señal de alarma, no un número para ajustar mirando el test.
Dos causas probables: (1) solo hay 50 positivos en test, así que 7 casos menos cambian
el recall casi 14 puntos; (2) el sobremuestreo puede memorizar parte de la minoría de train.
No se ha reentrenado ni movido el umbral después de ver el test; la mitigación futura sería
más regularización y validación cruzada (nivel medio), no tocar el test.

### Variables con más peso

Coeficientes del modelo final (ya estandarizado por el pipeline):

| Variable | Coeficiente |
| --- | --- |
| `age` | +1,920 |
| `work_type_children` | +1,789 |
| `work_type_Govt_job` | −0,782 |
| `smoking_status_smokes` | +0,598 |
| `work_type_Self-employed` | −0,449 |

La edad es la variable dominante; el tipo de trabajo y el hábito de fumar aportan señal.
`work_type_children` está muy correlacionado con edad baja: hay que leerlo con cautela.

### Baseline vs red neuronal

Métricas de **validación** de los cinco runs registrados en MLflow (mismo protocolo):

| Experimento | Recall | Precisión | F1 | AUC-ROC |
| --- | --- | --- | --- | --- |
| `baseline_logreg` (umbral 0,5) | 0,000 | 0,000 | 0,000 | 0,867 |
| `red_base` | 0,082 | 0,250 | 0,123 | 0,787 |
| `red_class_weight` | 0,367 | 0,148 | 0,211 | 0,748 |
| `red_umbral` | 0,306 | 0,136 | 0,189 | 0,748 |
| `red_regularizada` | **0,776** | 0,156 | **0,259** | 0,851 |

Aplicando la regla a esta tabla, la candidata ganadora en validación es
`red_regularizada` (recall 0,776 y precisión 0,156). La decisión definitiva del modelo
final corresponde a la issue #10, que deberá registrar ese run como `stage=final`.
El artefacto que consume hoy la API es el pipeline lineal del issue #7 (recall 0,755
en validación), interpretable y reproducible; se sustituirá al integrar la issue #10.
No se ha reajustado nada mirando el test. Las redes se ejecutaron con `MLPClassifier`
porque TensorFlow está bloqueado en este equipo (`backend=sklearn-MLP`).

### Limitaciones

- Dataset **retrospectivo**: indica si el paciente *tuvo* un ictus, no si lo tendrá.
- Solo un ~5 % de positivos (248 de 4981): la accuracy engaña y la precisión es frágil.
- Prototipo de apoyo a la decisión médica, no un diagnóstico ni un predictor de riesgo futuro.
- El salto train/test y el pequeño número de positivos en test exigen cautela al generalizar.

### Reproducibilidad

```bash
python -m src.preprocesado     # preprocesador ajustado solo con train
python -m src.evaluacion       # índices 60/20/20 con semilla 42
python -m src.desbalance       # estrategia y umbral (config.json)
python -m src.entrenar_final   # artefacto de la API
python -m src.train            # 5 experimentos en MLflow
python -m src.informe          # métricas del informe (test una sola vez)
pytest                         # 12 tests
```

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
