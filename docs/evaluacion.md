# Protocolo de evaluación

Acordado **antes** de entrenar ningún modelo para evitar ajustar mirando el test.
Implementado en [`src/evaluacion.py`](../src/evaluacion.py).

## 1. Semilla y splits

- Semilla global: **42** (`src.preprocesado.SEMILLA`).
- Split estratificado por la clase `stroke`: **60 % train / 20 % validación / 20 % test**.
- El dataset tiene ~5 % de positivos (248 de 4981); sin estratificar, algunos splits
  podrían tener muy pocos casos positivos.
- Los índices se guardan en `data/splits/splits.npz` y se generan con:

```bash
python -m src.evaluacion
```

El CSV no está en Git, pero estos índices sí: cualquier persona con el CSV puede
reproducir exactamente la misma partición.

## 2. Métricas fijas

Todos los experimentos, sin excepción, informan:

| Métrica | Por qué |
| --- | --- |
| **Recall** (principal) | De los pacientes que tuvieron ictus, cuántos detectamos. |
| Precisión | Evita que el modelo dispare demasiados falsos positivos. |
| F1 | Equilibrio entre recall y precisión. |
| AUC-ROC | Calidad de ranking, independiente del umbral. |

También se registra la matriz de confusión y, solo como contexto, la accuracy:
un modelo que siempre predice «no» da ~95 % de accuracy y es inútil aquí.

## 3. Regla de elección

Sobre **validación** (nunca sobre test):

1. Descartar experimentos con **precisión < 0,15**.
2. Entre los restantes, elegir el de **mayor recall**.
3. Empates: desempatar por F1 y después por AUC-ROC.
4. Si ningún experimento llega a precisión 0,15, **no se relaja la regla**: se revisa
   el umbral o las estrategias de desbalance.

Esto se implementa en `elegir_configuracion(resultados)` (`src/desbalance.py`). El
experimento ganador queda registrado como `stage=final` en MLflow.

**Ajuste del suelo de precisión (issue #7, antes de evaluar el test):** se empezó con
0,30, pero con solo un 5 % de positivos ninguna estrategia alcanzaba esa precisión sin
perder casi todo el recall. El protocolo se refina a 0,15 por el coste asimétrico del
error: un falso positivo implica una revisión médica, mientras que un falso negativo
pierde un caso real. Este cambio se decide con métricas de **validación**, nunca con el
test, y queda registrado aquí para que la regla siga siendo explícita e inambigua.

## 4. Test, una sola vez

- Durante el desarrollo solo se miran métricas de **validación**.
- El test se evalúa **una sola vez**, al final, con el modelo y el umbral ya elegidos,
  mediante `evaluar_test(...)`.
- No se ajusta nada después de ver el test. Si la diferencia train/test supera
  5 puntos, se documenta y explica en el informe; no se reentrena mirando el test.

## 5. Umbral

El umbral de decisión se elige barriendo 0,1–0,9 sobre validación y aplicando
la misma regla del apartado 3. Se guarda en la configuración del modelo final
y lo usa la API.
