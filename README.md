# Proyecto Data Science: riesgo de ictus con redes neuronales y MLOps

## Puesta en marcha

Requiere Python 3.12 o superior (probado también con 3.14, incluido TensorFlow 2.22).

```bash
# 1. Clonar y entrar
git clone https://github.com/IA-P1-BCN/Proyecto-ictus-Nayeli-Carla.git
cd Proyecto-ictus-Nayeli-Carla

# 2. Entorno virtual e instalación
python -m venv .venv
source .venv/bin/activate          # bash/zsh (macOS, Linux)
# source .venv/bin/activate.fish   # fish
# .venv\Scripts\activate           # Windows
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

### Modelo final en MLflow

```bash
python -m src.entrenar_final    # artefacto + config.json (umbral, features, versión)
python -m src.registrar_final   # run "modelo_final" con tag stage=final
```

`src/registrar_final.py` no reentrena: sube a MLflow el mismo artefacto que usa la API.
Crea un run `modelo_final` con el tag **`stage=final`**, sus parámetros, sus métricas de
validación y la decisión de [`reports/comparativa_decision.json`](reports/comparativa_decision.json),
y registra el modelo `ictus-riesgo` con el alias **`final`**. En la UI se filtra con
`tags.stage = "final"`.

## API (FastAPI)

Primero generamos el artefacto y arrancamos la API:

```bash
python -m src.entrenar_final
uvicorn api.app:app --reload
```

La documentación interactiva está en `http://127.0.0.1:8000/docs` (la raíz `/` redirige ahí). Comprobación rápida:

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

Respuesta: `probabilidad`, `clase` (según el umbral guardado), `umbral`, `modelo_version` y `registro_id` (ver «Registro de predicciones»).
`bmi` puede omitirse: el pipeline lo imputa. Los campos inválidos devuelven 422 y, si
falta el artefacto, `/health` devuelve `degraded` y `/predict` un 503.

## Registro de predicciones (base de datos)

Cada `POST /predict` se guarda automáticamente con SQLAlchemy en la tabla `predicciones`
([`src/db.py`](src/db.py)). La base de datos se elige con la variable `DATABASE_URL`:

| Entorno | `DATABASE_URL` |
| --- | --- |
| Local (por defecto) | `sqlite:///predictions.db` (archivo ignorado por Git) |
| Producción | `postgresql://usuario:clave@host/bd` (por ejemplo, Postgres de Render) |

Esquema de la tabla `predicciones`:

| Columna | Tipo | Contenido |
| --- | --- | --- |
| `id` | entero (PK) | Identificador; la API lo devuelve como `registro_id` |
| `creado_en` | fecha y hora | Momento de la predicción, en UTC |
| `entrada` | JSON | Los 10 campos del paciente tal como llegaron (`bmi` puede ser `null`) |
| `probabilidad` | real | Probabilidad de ictus que da el modelo |
| `clase` | entero | 0 o 1, según el umbral |
| `umbral` | real | Umbral usado (0,55) |
| `modelo_version` | texto | Versión del artefacto (`config.json`) |

Consultar los registros:

```bash
curl "http://127.0.0.1:8000/predicciones?limite=10"   # API: de la más reciente a la más antigua
python -m src.db --limite 10                         # terminal
```

Si la base de datos falla, **la API sigue prediciendo**: el error queda en el log,
`registro_id` vale `null` y `/health` indica `"base_datos": "no disponible"`.

## Demo (Streamlit)

```bash
python -m src.entrenar_final   # solo si falta modelos/modelo_final.joblib
streamlit run app.py           # abre http://localhost:8501
```

[`app.py`](app.py) carga el artefacto final y usa la misma función `predecir_paciente()` que
la API, así que da el mismo resultado sin arrancar la API y sin reentrenar nada.

- **Formulario** con los 10 campos del paciente. El BMI puede marcarse como desconocido: lo imputa el pipeline.
- **Resultado:** probabilidad, umbral (0,55) y un mensaje sin alarmismo («prioridad de revisión» o
  «sin prioridad según el modelo», con el aviso de que no descarta el riesgo).
- **¿Qué ha pesado?:** los factores que más suben o bajan la probabilidad de ese paciente
  (coeficiente × valor estandarizado).
- **Barra lateral:** métricas de validación y test, regla de elección y limitaciones.

Casos precargados (pacientes reales de validación) para una demo de menos de 2 minutos:

| Botón | Paciente | Probabilidad | Para qué sirve |
| --- | --- | --- | --- |
| Alto riesgo | 80 años, hipertensión, cardiopatía, glucosa 175 | 92 % | Ictus real que el modelo detecta |
| Bajo riesgo | 25 años, sin factores de riesgo | 2 % | Paciente sano que no se marca |
| Caso que el modelo falla | 59 años, sin hipertensión ni cardiopatía | 45 % | Ictus real por debajo del umbral: el límite del modelo |

## Docker

La imagen instala solo `requirements-api.txt` (sin TensorFlow, MLflow ni notebooks) y copia
únicamente `api/`, `src/` y `modelos/`. El CSV y `mlruns/` quedan fuera con `.dockerignore`.

```bash
# Solo la API (guarda las predicciones en una SQLite dentro del contenedor):
docker build -t ictus-api .
docker run -p 8000:8000 ictus-api

# API + Postgres, igual que en Render:
docker compose up --build
API_PORT=8001 docker compose up --build   # si el puerto 8000 ya está ocupado
```

El contenedor escucha en el puerto de la variable `PORT` (8000 por defecto; Render usa 10000).
Con compose, las predicciones se guardan en el servicio `db` (Postgres 17, volumen `pgdata`).
Sus credenciales son solo para el entorno local.

Verificación dentro del contenedor:

```bash
curl http://127.0.0.1:8000/health
docker ps                    # el estado debe ser healthy
```

El `HEALTHCHECK` del `Dockerfile` llama a `/health` cada 30 s. Si el daemon de Docker no
está arrancado en tu equipo, no se puede ejecutar `docker build`; en ese caso la demo local
con `uvicorn` sigue funcionando igual.

## Despliegue en Render

La API está pensada para desplegarse en [Render](https://render.com) con el plan gratuito.
[`render.yaml`](render.yaml) es un *Blueprint*: Render lo lee y crea dos recursos conectados.

| Recurso | Qué es |
| --- | --- |
| `ictus-api` | Servicio web que construye el `Dockerfile` desde la rama `main` |
| `ictus-db` | Postgres gratuito; su URL se inyecta en `DATABASE_URL` |

El repositorio no contiene secretos: la contraseña de Postgres la genera Render.

**Desplegar (una sola vez):**

1. En Render: **New → Blueprint** y conectar este repositorio de GitHub.
2. Render detecta `render.yaml` y muestra `ictus-api` e `ictus-db`. Pulsar **Apply**.
3. Esperar a que termine el primer despliegue (unos minutos) y abrir la URL del servicio.

Cada merge en `main` vuelve a desplegar la API automáticamente.

**URL pública:** https://ictus-api-jnho.onrender.com (documentación interactiva en [`/docs`](https://ictus-api-jnho.onrender.com/docs)). Verificada el 17/12/2026: `/health`, `/predict` y `/predicciones` responden y las predicciones se guardan en Postgres.

```bash
URL=https://ictus-api-jnho.onrender.com
curl $URL/health                       # {"status": "ok", ..., "base_datos": "ok"}
curl -X POST $URL/predict -H "Content-Type: application/json" -d '{"gender": "Female", "age": 67, "hypertension": 0, "heart_disease": 1, "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 228.69, "bmi": 36.6, "smoking_status": "formerly smoked"}'
curl "$URL/predicciones?limite=5"
```

La documentación interactiva está en `$URL/docs`.

**Limitaciones del plan gratuito:**

- **Arranque en frío:** el servicio se duerme tras 15 minutos sin peticiones. La siguiente
  petición tarda alrededor de un minuto en responder. Antes de una demo, abrir `/health` y esperar
  a que conteste.
- **Postgres caduca a los 30 días** de crearse (más 14 días de gracia) y no tiene copias de
  seguridad. Solo puede haber una base de datos gratuita por cuenta.
- Recursos mínimos: suficiente para este modelo, pero lento si llegan muchas peticiones a la vez.

**Plan B si Render falla o está dormido:** la misma API en local, con `uvicorn api.app:app`
(SQLite) o con `docker compose up --build` (Postgres). La app de Streamlit no depende de la
API: `streamlit run app.py` funciona sin internet.

## Tests

```bash
pytest
```

`tests/test_preprocesado.py` cubre nulos, tipos, forma de salida, determinismo y categorías
no vistas; `tests/test_api.py` comprueba `/health`, `/predict` con un paciente válido,
un paciente sin `bmi` y cuatro entradas inválidas (campo faltante, tipo incorrecto,
valor fuera de rango y categoría desconocida). Usan fixtures pequeñas: no leen el CSV.

`tests/test_prediccion.py` comprueba el artefacto final: la configuración está completa,
`predecir_paciente()` aplica el umbral guardado, el modelo se carga y predice en un proceso
limpio y, paciente a paciente, reproduce las métricas de validación del notebook
`05_comparativa.ipynb`. Este último test se salta si no está el CSV.

`tests/test_db.py` comprueba que cada predicción se guarda y se puede consultar, que la API
responde aunque falle el guardado y que las URLs de Postgres se adaptan al driver. Los tests
usan una SQLite temporal (`tests/conftest.py`), nunca `predictions.db`.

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

Comparativa completa en [`notebooks/05_comparativa.ipynb`](notebooks/05_comparativa.ipynb) (issue #8):
los tres candidatos, entrenados solo con train, con el mismo preprocesado y barrido de umbrales
0,10–0,90 en **validación**. Se muestra la mejor configuración de cada uno que cumple la regla:

| Candidato | Umbral | Recall | Precisión | F1 | AUC-ROC | Ictus detectados |
| --- | --- | --- | --- | --- | --- | --- |
| **`logreg_sobremuestreo`** (final) | 0,55 | **0,755** | 0,152 | 0,253 | 0,860 | **37 de 49** |
| `logreg_balanced` (baseline, #4) | 0,60 | 0,673 | 0,153 | 0,249 | 0,864 | 33 de 49 |
| `red_keras` (Keras, #6) | 0,65 | 0,633 | 0,172 | 0,271 | 0,853 | 31 de 49 |

La red Keras no mejora al baseline: para llegar a precisión 0,15 necesita subir el umbral
y pierde 6 ictus frente al modelo final. Las curvas ROC y precision-recall de los tres casi
se solapan: ordenan a los pacientes de forma muy parecida. Con datos tabulares pequeños y
una variable dominante (`age`), el modelo lineal basta y es más fácil de explicar.

Runs de MLflow (`python -m src.train`, backend `keras`, métricas de validación con el umbral
de cada run):

| Experimento | Recall | Precisión | F1 | AUC-ROC |
| --- | --- | --- | --- | --- |
| `baseline_logreg` (umbral 0,5) | 0,000 | 0,000 | 0,000 | 0,867 |
| `red_base` | 0,163 | 0,170 | 0,167 | 0,723 |
| `red_class_weight` | 0,184 | 0,115 | 0,142 | 0,728 |
| `red_umbral` | 0,184 | 0,118 | 0,144 | 0,728 |
| `red_regularizada` | 0,653 | 0,155 | 0,250 | 0,814 |
| **`modelo_final`** (`stage=final`) | **0,755** | 0,152 | 0,253 | 0,860 |

Las redes sin Dropout ni EarlyStopping (`red_base`, `red_class_weight`, `red_umbral`) entrenan
300 épocas y sobreajustan (AUC-ROC ~0,72). `red_regularizada` mejora mucho, pero tampoco
supera al modelo final. Una versión anterior de esta tabla se generó con `MLPClassifier`
de scikit-learn porque TensorFlow no se podía cargar en ese equipo; ahora las redes son Keras.

### Regla de elección del modelo final

Fijada en [`docs/evaluacion.md`](docs/evaluacion.md) **antes** de entrenar y aplicada solo
sobre **validación**:

1. Se descartan los experimentos con **precisión < 0,15**.
2. Entre los restantes, gana el de **mayor recall**.
3. Empates: se desempata por F1 y después por AUC-ROC.
4. Si ninguno llega a 0,15, no se relaja la regla: se revisan umbrales o estrategias.

**Por qué esta regla:** en un cribado, un falso negativo es un ictus que no se detecta,
mientras que un falso positivo solo implica una revisión médica. Por eso se maximiza el recall,
con un suelo de precisión para que el modelo no marque a casi todos los pacientes.

**Resultado:** gana `logreg_sobremuestreo` con **umbral 0,55** (recall 0,755, precisión 0,152).
La decisión se guardó en [`reports/comparativa_decision.json`](reports/comparativa_decision.json)
antes de mirar el test. Es el artefacto que usa la API (`modelos/modelo_final.joblib` +
`modelos/config.json`) y está registrado en MLflow con `stage=final`.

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
python -m src.registrar_final  # modelo final en MLflow (stage=final)
python -m src.informe          # métricas del informe (test una sola vez)
pytest                         # 25 tests
```

## Estructura del repositorio

```
├── data/            # CSV ignorado por Git + índices de splits
├── notebooks/       # EDA y experimentación
├── src/             # preprocesado, entrenamiento, predicción
├── api/             # FastAPI
├── app.py           # demo de Streamlit
├── render.yaml      # despliegue en Render (API + Postgres)
├── modelos/         # artefactos (pipeline + configuración)
├── tests/           # pytest
├── docs/            # protocolo de evaluación y guion de la demo
├── reports/figures/ # gráficos generados
├── requirements.txt
├── .env.example
└── README.md
```

## Flujo de trabajo

- `main`: estado estable, para la entrega.
- `dev`: rama de integración del equipo (rama por defecto).
- Una rama por issue, creada desde la propia issue (`N-hito-...`) o como `feat/issue-N-...`.
  Se integra en `dev` con una Pull Request que la cierra (`Closes #N`).
- Commits con el formato `tipo(#issue): qué cambia` (`feat`, `fix`, `docs`, `test`, `build`).
- Tablero Kanban: [Proyecto ictus · Nayeli & Carla](https://github.com/orgs/IA-P1-BCN/projects/83)
  (Backlog → In progress → In review → Done).

Cada commit debe explicar **qué** cambia y por qué. No se suben datos, `mlruns/` ni secretos.

## Presentación

Guion de la demo, cifras clave, reparto de preguntas y plan B en
[`docs/guion_demo.md`](docs/guion_demo.md).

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
