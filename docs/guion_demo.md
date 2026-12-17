# Guion de la demo y reparto de preguntas

Presentación técnica de 8–10 minutos con demo en vivo. Todo funciona **en local, sin internet
y sin reentrenar**: la app y la API cargan el artefacto guardado en `modelos/`.

## Antes de empezar (5 min antes)

```bash
cd Proyecto-ictus-Nayeli-Carla
source .venv/bin/activate              # fish: source .venv/bin/activate.fish
streamlit run app.py                   # pestaña 1: http://localhost:8501
uvicorn api.app:app                    # pestaña 2 (otra terminal): http://127.0.0.1:8000/docs
mlflow ui --backend-store-uri mlruns   # pestaña 3 (otra terminal): http://127.0.0.1:5000
```

- [ ] `data/stroke_dataset.csv` está en su sitio (solo hace falta para los notebooks).
- [ ] `mlruns/` tiene los runs (si no: `python -m src.train` y `python -m src.registrar_final`).
- [ ] Las tres pestañas abiertas y la app en el caso «Bajo riesgo».
- [ ] Notebooks abiertos con resultados ya ejecutados: `01_eda`, `05_comparativa`.
- [ ] Zoom del navegador al 125 % para que se lea en el proyector.

## Guion (≈ 9 min)

| # | Tiempo | Quién | Qué se cuenta | Qué se enseña |
| --- | --- | --- | --- | --- |
| 1 | 1 min | Nayeli | **Problema.** El hospital quiere priorizar pacientes antes de la consulta. Es un cribado: perder un ictus cuesta más que una revisión de más. | Título del README |
| 2 | 1 min | Nayeli | **Datos.** 4981 pacientes, solo 248 ictus (5 %). Un modelo que dice siempre «no» acierta el 95 % y no sirve: la métrica es el **recall**. La edad es la variable dominante. | `01_eda`: gráfico del target y tasa por edad |
| 3 | 1,5 min | Carla | **Cómo evitamos hacer trampa.** Split 60/20/20 estratificado, preprocesado ajustado solo con train, regla de elección fijada antes de entrenar y test mirado una sola vez. | `docs/evaluacion.md` |
| 4 | 1 min | Carla | **Desbalance.** `class_weight`, sobremuestreo y barrido de umbral. Gana sobremuestreo con umbral 0,55. | `02_desbalance` o la UI de MLflow |
| 5 | 1,5 min | Nayeli | **¿Red neuronal o modelo lineal?** La red Keras (Dropout + EarlyStopping) no supera a la regresión logística: las curvas ROC casi se solapan. Con datos tabulares pequeños, el modelo simple gana y es explicable. | `05_comparativa`: tabla y curvas ROC/PR |
| 6 | 2 min | Nayeli | **Demo en vivo.** Tres casos: alto riesgo (92 %), bajo riesgo (2 %) y el caso que el modelo falla (45 %, por debajo del umbral). | App de Streamlit |
| 7 | 0,5 min | Carla | **Se puede usar desde otro sistema.** Misma predicción por la API. | `/docs` de FastAPI → `POST /predict` |
| 8 | 0,5 min | Carla | **Resultado y limitaciones.** En test detecta 33 de 50 ictus (recall 0,66) con muchos falsos positivos. Datos retrospectivos: no predice un ictus futuro. | README, «Informe de rendimiento» |

**Frase de cierre:** «Es un prototipo de apoyo al cribado: detecta 2 de cada 3 ictus y deja claro
dónde falla. El siguiente paso sería validarlo con datos clínicos reales y prospectivos.»

## Cifras que hay que saber de memoria

| Dato | Valor |
| --- | --- |
| Pacientes / ictus | 4981 / 248 (~5 %) |
| Modelo final | Regresión logística + sobremuestreo, umbral **0,55** |
| Validación | Recall **0,755** (37 de 49), precisión 0,152, AUC-ROC 0,860 |
| Test (una vez) | Recall **0,66** (33 de 50), precisión 0,138, AUC-ROC 0,808 |
| Red Keras (mejor config. que cumple la regla) | Recall 0,633, precisión 0,172 en validación (umbral 0,65) |
| Diferencia de recall train/test | 13,9 puntos (ver «Preguntas difíciles») |

## Reparto de preguntas

Cada una responde primero lo suyo, pero **las dos deben poder contestar cualquier pregunta**.

| Tema | Responde primero | Dónde está |
| --- | --- | --- |
| EDA, nulos, `smoking_status = Unknown` | Nayeli | `notebooks/01_eda.ipynb` |
| Baseline y por qué la accuracy no sirve | Nayeli | `notebooks/03_baseline.ipynb` |
| Red Keras: arquitectura, Dropout, EarlyStopping, curvas | Nayeli | `notebooks/04_red_keras.ipynb` |
| Comparativa, elección del modelo, falsos negativos | Nayeli | `notebooks/05_comparativa.ipynb` |
| Modelo final, `stage=final` en MLflow | Nayeli | `src/registrar_final.py` |
| App de Streamlit | Nayeli | `app.py` |
| Estructura, preprocesado sin fuga de datos | Carla | `src/preprocesado.py` |
| Protocolo de evaluación y regla de elección | Carla | `docs/evaluacion.md` |
| Desbalance y umbral | Carla | `src/desbalance.py`, `notebooks/02_desbalance.ipynb` |
| MLflow: los 5 experimentos | Carla | `src/train.py` |
| API FastAPI y validación de entradas | Carla | `api/app.py` |
| Tests y Docker | Carla | `tests/`, `Dockerfile` |

## Preguntas difíciles (respuestas cortas)

**¿Por qué una regresión logística si el proyecto es de redes neuronales?**
Porque la regla de elección se fijó antes y la aplicamos sin cambiarla. La red Keras no ordena
mejor a los pacientes (AUC 0,853 frente a 0,860) y, con la misma precisión mínima, detecta menos
ictus. El modelo lineal además es explicable para un médico.

**El recall cae de 0,80 en train a 0,66 en test. ¿Hay overfitting?**
Supera el aviso de 5 puntos y lo documentamos. Dos causas: en test solo hay 50 ictus, así que cada
caso mueve el recall 2 puntos; y el sobremuestreo puede memorizar parte de la minoría. No
reajustamos nada mirando el test: la mitigación sería más regularización y validación cruzada.

**¿Por qué la precisión es tan baja (0,14)?**
Porque priorizamos no perder ictus. De cada 7 pacientes marcados, 1 tuvo un ictus. En un cribado
eso significa revisiones de más, no diagnósticos erróneos. El suelo de 0,15 evita que el modelo
marque a todo el mundo.

**¿Por qué bajasteis el suelo de precisión de 0,30 a 0,15?**
Ninguna estrategia llegaba a 0,30 sin perder casi todo el recall. Se cambió con métricas de
validación, antes de mirar el test, y quedó escrito en `docs/evaluacion.md`.

**¿Qué pacientes falla el modelo?**
Ictus en personas de mediana edad (55 años de media) sin hipertensión ni cardiopatía y con la glucosa
normal. 11 de los 12 los fallan los tres modelos: con estas variables no se distinguen de los sanos.

**¿Por qué la `loss` de train está por encima de la `val_loss` en la red?**
El Dropout solo actúa al entrenar (la red trabaja con el 70 % de las neuronas) y la `loss` de train
es la media de la época. No indica un problema.

**¿Cómo sabéis que la app da lo mismo que el notebook?**
App y API usan la misma función, `predecir_paciente()`. Un test comprueba que, paciente a paciente,
reproduce las métricas de validación del notebook de comparativa.

**`work_type = children` tiene un coeficiente alto. ¿Ser niño aumenta el riesgo?**
No. Está muy ligado a la edad (7 años de media) y el modelo lo combina con ella. Por eso los
coeficientes de variables relacionadas con la edad hay que leerlos con cautela.

## Plan B

- **La app no arranca:** `.venv/bin/streamlit run app.py`. Si falta el modelo: `python -m src.entrenar_final`.
- **Falla un portátil:** las dos tenemos el repo clonado y el `.venv` preparado.
- **No hay proyector o falla la pantalla:** capturas de los notebooks en `reports/figures/`.

## Ensayo

- [ ] Ensayo completo cronometrado (objetivo: menos de 10 min).
- [ ] Cada una contesta en voz alta dos preguntas del bloque de la otra.
- [ ] Demo probada en el portátil que se usará el día de la entrega.
