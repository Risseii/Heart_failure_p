# Predicción de mortalidad por insuficiencia cardíaca

Proyecto final de ciencia de datos: a partir de datos clínicos de 299 pacientes con insuficiencia cardíaca, se construye y evalúa un modelo que predice si el paciente fallece durante el seguimiento (`DEATH_EVENT`).

El análisis completo está en un único notebook: [Heart failure prediction.ipynb](Heart%20failure%20prediction.ipynb).

## Datos

- **Fuente:** [Heart Failure Clinical Data (Kaggle)](https://www.kaggle.com/datasets/andrewmvd/heart-failure-clinical-data)
- **Archivo:** `heart_failure_clinical_records_dataset.csv`
- **Tamaño:** 299 pacientes, 12 variables clínicas y la variable objetivo.
- **Desbalance:** 96 fallecidos (32 %) y 203 supervivientes (68 %).

## Qué hace el notebook

1. **Análisis exploratorio (EDA):** distribuciones, correlaciones entre variables y relación de cada variable con la mortalidad.
2. **Partición estratificada** train / test (80 % / 20 %). El test no se toca hasta la evaluación final.
3. **Comparación de modelos** con validación cruzada estratificada 5×3 sobre el train, dentro de un `Pipeline` (sin fuga de datos): regresión logística, Random Forest, XGBoost, LightGBM, CatBoost y una red neuronal (MLP).
4. **Ajuste de hiperparámetros** (`RandomizedSearchCV`) de los 3 mejores modelos.
5. **Evaluación final en test** con matriz de confusión, curvas ROC y Precision-Recall, **elección del umbral de decisión** (máximo F2, calculado solo con el train) y **calibración**.
6. **Interpretabilidad:** importancia por permutación y SHAP.
7. **Escenario realista sin la variable `time`** (ver más abajo).

## Resultados principales

`time` es el periodo de seguimiento hasta el desenlace: los pacientes que fallecen tienen un seguimiento corto. En un uso real **no se conoce al evaluar al paciente**, así que las cifras con `time` son optimistas. Por eso el análisis se hace en los dos escenarios.

| Resultado en test (60 pacientes, 19 fallecidos) | Con `time` | Sin `time` (realista) |
|---|---|---|
| Modelo elegido | Random Forest | Regresión logística |
| ROC-AUC | 0,914 | 0,755 |
| PR-AUC | 0,827 | 0,612 |
| Recall de fallecidos (umbral 0,5) | 0,68 | 0,53 |
| Recall de fallecidos (umbral ajustado) | 0,84 (umbral 0,39) | 0,79 (umbral 0,44) |
| Precisión (umbral ajustado) | 0,64 | 0,56 |

**Conclusiones:**

- Con `time`, varios modelos alcanzan ROC-AUC ≈ 0,91 y ninguno se distingue claramente de los demás.
- Sin `time`, el ROC-AUC baja a ≈ 0,76 en test (≈ 0,77–0,79 en validación cruzada): el modelo ordena a los pacientes por riesgo de forma moderada.
- Las variables más influyentes sin `time` son la **fracción de eyección**, la **creatinina sérica** y la **edad**. Las variables binarias (anemia, diabetes, sexo, tabaquismo) casi no influyen.
- Lo que más mejora la detección de fallecidos es **ajustar el umbral de decisión**, a costa de más falsas alarmas.
- La red neuronal no supera a los modelos clásicos, algo esperable con tan pocos datos.

## Limitaciones

- Dataset pequeño (299 pacientes) y de una sola fuente; el test tiene solo ~60 pacientes, por lo que las métricas sobre él tienen mucha incertidumbre.
- Las probabilidades del modelo ordenan bien el riesgo pero **no están calibradas**: no deben leerse como riesgos reales.
- **No es apto para uso clínico.** Es un ejercicio de análisis y modelado.

## Cómo ejecutarlo

### En local (VS Code / Jupyter)

Requiere Python 3.11 (probado con 3.11.15).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (en Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

Abre el notebook, selecciona el kernel `.venv` y ejecuta todas las celdas. El CSV debe estar en la misma carpeta que el notebook.

### En Google Colab

Sube el notebook y el CSV a `Mi unidad/Colab Notebooks/Proyectofinal_codigofacilito/` y ejecuta todas las celdas. El notebook detecta Colab, monta Drive e instala `catboost` y `shap` automáticamente.

## Estructura del repositorio

```
├── Heart failure prediction.ipynb               # análisis completo
├── heart_failure_clinical_records_dataset.csv   # datos
├── requirements.txt                             # dependencias
└── README.md
```
