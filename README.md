# ML1_ExamenAplicado_Bermeo_Martin

## Diagnóstico Predictivo de Enfermedad Arterial Coronaria en Cohorte Multicéntrica Internacional

- **Autor:** Martín Bermeo
- **Asignatura:** Machine Learning I — Escuela de Ingeniería, Universidad Mayor
- **Notebook principal (ejecutado y compatible con Google Colaboratory):** `ML1_ExamenAplicado_Bermeo_Martin.ipynb`

---

## 1. Descripción del Dataset y URL Pública Verificable

- **Nombre del dataset:** *Heart Disease Data Set (Multi-Center Processed Cohort: Cleveland, Hungarian, Switzerland & VA Long Beach)*
- **Fuente oficial:** UCI Machine Learning Repository (ID #45)
- **URL pública verificable:** https://archive.ics.uci.edu/dataset/45/heart+disease
- **URL directa de descarga automática (usada en el notebook):** https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/
- **Dimensiones:** **920 observaciones** y **15 columnas** (14 variables predictoras clínicas originales —5 numéricas continuas y 9 categóricas nominales/ordinales; 12 predictores activos tras eliminar `ca` y `thal` por superar el 50% de nulos estructurales— más 1 variable objetivo `target`).
- **Variable objetivo (`target`):** Diagnóstico angiográfico de Enfermedad Arterial Coronaria (`1` = estenosis luminal $> 50\%$ en al menos un vaso coronario mayor, 55.33%; `0` = ausencia de estenosis significativa, 44.67%).

---

## 2. Tipo de Tarea

- **Tarea principal:** **Clasificación binaria supervisada** (`Accuracy`, `Precision`, `Recall`, `F1-score (macro)` y `ROC-AUC`), complementada con **análisis no supervisado** de reducción de dimensionalidad (`PCA`) y segmentación de perfiles clínicos (`K-Means`).

---

## 3. Metodología Resumida (Sin Data Leakage)

1. **Auditoría de calidad de datos y EDA:** Análisis de valores faltantes explícitos (`?`) y valores centinela fisiológicamente imposibles (`trestbps = 0` mmHg y `chol = 0` mg/dL recodificados a `NaN`), eliminación justificada de columnas con $>50\%$ de nulos (`ca`: 66.41%, `thal`: 52.83%), detección de outliers mediante rango intercuartílico (`IQR`), verificación de balance de clases (55.33% vs 44.67%, `class_weight=None`) y análisis de correlación de Pearson y multicolinealidad ($|r|_{\max} = 0.4212 < 0.85$).
2. **Partición y preprocesamiento sin fuga de información:** División `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` **antes** de cualquier transformación (`X_train`: 736 filas, `X_test`: 184 filas). Construcción de `ColumnTransformer` con `SimpleImputer(strategy='median')` + `StandardScaler()` para variables numéricas continuas, `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder()` para nominales y `SimpleImputer(strategy='most_frequent')` + `OrdinalEncoder()` con jerarquía clínica explícita para ordinales (`restecg`, `slope`), ajustado únicamente con `.fit_transform(X_train)` y aplicado con `.transform(X_test)`.
3. **Aprendizaje no supervisado:** Aplicación de `PCA` reteniendo `n_components = 8` (**85.83%** de varianza explicada, dentro del rango 80%–90%), análisis de *loadings* en `PC1` y `PC2`, y clustering `K-Means` evaluado para $K \in [2, 10]$ mediante método del codo y `Silhouette Score` (óptimo en $K = 2$, `Silhouette = 0.1465`).
4. **Modelado supervisado con validación cruzada (`cv=5`):** Ajuste de hiperparámetros con `GridSearchCV(cv=5)` fijando `random_state=42` para `LogisticRegression` penalizada ($L_2$, `C in [0.001, 0.01, 0.1, 1, 10, 100]`), `RandomForestClassifier` y `GradientBoostingClassifier`, seguido de evaluación sobre `X_test`, análisis de importancia de variables (`feature_importances_`) y auditoría clínica de las 10 observaciones con mayor error.

---

## 4. Resultados del Mejor Modelo en Conjunto de Prueba (`X_test`)

El modelo seleccionado por la métrica principal (**`ROC-AUC`**) es **`Random Forest`** (`n_estimators=100`, `max_depth=8`, `min_samples_split=10`, `random_state=42`):

| Modelo | ROC-AUC (Test) | F1-score (macro) | Accuracy | Precision | Recall | ROC-AUC (CV=5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Seleccionado)** | **0.9232** | **0.8278** | **0.8315** | **0.8257** | **0.8824** | **0.8807** |
| Logistic Regression (L2, `C=1`) | 0.9211 | 0.8331 | 0.8370 | 0.8273 | 0.8922 | 0.8877 |
| Gradient Boosting (`max_depth=2`, `n_estimators=100`) | 0.9210 | 0.8284 | 0.8315 | 0.8318 | 0.8725 | 0.8759 |

La tabla completa exportada con tiempos de entrenamiento e inferencia se encuentra en [`resultados_comparativos_modelos.csv`](resultados_comparativos_modelos.csv) y todas las visualizaciones a `150 dpi` están almacenadas en la carpeta [`figures/`](figures/).

---

## 5. Enlace al Video de Presentación (Máximo 8 minutos)

- **Video explicativo (YouTube no listado / Google Drive / OneDrive):** `https://drive.google.com/file/d/1PigDodVkMfHBYXNpuComj2FoChGdinQV/view?usp=sharing`

---

## 6. Instrucciones para Reproducir el Análisis

### Opción A — Google Colaboratory (Directo)
1. Subir el archivo `ML1_ExamenAplicado_Bermeo_Martin.ipynb` a [Google Colaboratory](https://colab.research.google.com/).
2. Seleccionar **Entorno de ejecución $\rightarrow$ Ejecutar todas** (*Runtime $\rightarrow$ Run all*). El notebook descargará automáticamente los datos oficiales desde UCI ML Repository y generará todas las métricas, tablas y figuras en `figures/`.

### Opción B — Ejecución Local
```bash
pip install -r requirements.txt
jupyter notebook ML1_ExamenAplicado_Bermeo_Martin.ipynb
```

---

## 7. Declaración de Uso de Inteligencia Artificial Generativa

En cumplimiento con la normativa de integridad académica establecida en la ficha de evaluación de la Escuela de Ingeniería de la Universidad Mayor, se declara explícitamente el uso de herramientas de Inteligencia Artificial generativa como asistencia técnica de apoyo en la estructuración de código Python (`scikit-learn` / `matplotlib` / `seaborn`), formateo de documentación Markdown y verificación metodológica del pipeline libre de *data leakage*. La revisión crítica de resultados, validación de ejecución e interpretación final para la defensa oral en video son responsabilidad del autor.
