# ML1_ExamenAplicado_Contreras_Ruben

Examen aplicado de **Machine Learning I** · Universidad Mayor, Escuela de Ingeniería
**Estudiante:** Rubén Contreras

Predicción del precio de venta de viviendas en Ames, Iowa: análisis exploratorio, PCA, K-Means y
cuatro modelos de regresión comparados sin fuga de información.

## Dataset

| Campo | Valor |
|---|---|
| Nombre | House Prices: Advanced Regression Techniques (Ames Housing) |
| Fuente | Kaggle |
| URL | https://www.kaggle.com/c/house-prices-advanced-regression-techniques |
| Tamaño | 1.460 filas × 81 columnas (79 predictoras, `Id` y el objetivo) |
| Variable objetivo | `SalePrice`, precio de venta en dólares |
| **Tipo de tarea** | **Regresión** |

`data/train.csv` es el conjunto de entrenamiento de la competencia (el único con la variable
objetivo). La copia se obtuvo del espejo público de OpenML (id 42165) y se incluye para que el
análisis se pueda reproducir sin cuenta de Kaggle.

## Metodología

1. **EDA.** Valores faltantes (la mayoría significa "la casa no tiene ese elemento"), outliers por
   IQR, asimetría del objetivo (1,88 → se modela `log1p`), correlaciones y multicolinealidad.
2. **Partición 80/20** con `random_state=42`, antes de cualquier transformación.
3. **Preprocesamiento** con `ColumnTransformer`: recorte de extremos a 3·IQR, imputación por
   mediana y moda, `OrdinalEncoder` para escalas de calidad, `OneHotEncoder` para nominales y
   `StandardScaler`. Todo se ajusta solo con entrenamiento.
4. **PCA:** 27 componentes explican el 80,4 % de la varianza. El primero resume calidad y
   equipamiento y tiene una correlación de 0,91 con el log-precio.
5. **K-Means (K = 3):** casas modernas y equipadas, tradicionales, y antiguas sin garaje.
6. **Modelos:** Ridge, Lasso, Random Forest y Gradient Boosting, con `GridSearchCV` (cv = 5) sobre
   un `Pipeline` que incluye el preprocesamiento, para que no haya fuga entre pliegues.
7. **Interpretación:** importancia de variables, comparación con el EDA y análisis de los 10
   mayores errores.

## Resultados

Mejor modelo: **Ridge (`alpha = 10`)**, evaluado sobre el conjunto de prueba (292 viviendas).

| Métrica | Valor en test |
|---|---|
| RMSE | 24.326 USD |
| MAE | 15.016 USD |
| R² | 0,9229 |
| MAPE | 8,93 % |
| RMSE en entrenamiento | 22.349 USD (razón test/train = 1,09) |

Comparación de los cuatro modelos en test (detalle en `results/comparacion_modelos.csv`):

| Modelo | RMSE (USD) | MAE (USD) | R² | MAPE |
|---|---|---|---|---|
| **Ridge** | **24.326** | **15.016** | **0,9229** | **8,93 %** |
| Lasso | 24.667 | 15.094 | 0,9207 | 9,12 % |
| Gradient Boosting | 29.426 | 16.027 | 0,8871 | 9,40 % |
| Random Forest | 29.953 | 17.369 | 0,8830 | 10,09 % |

Lo que más pesa en el precio: superficie habitable, superficie del sótano y calidad general. El
modelo falla sobre todo en ventas no normales y en casas de más de 500.000 dólares: diez viviendas
concentran el 55 % del error cuadrático.

## Video

Enlace al video de presentación (máx. 8 minutos): <https://drive.google.com/file/d/1D1Dx3pkDM1EsutkxOSmGxGZgGBsmYslu/view?usp=sharing>

## Cómo reproducir el análisis

Requiere Python 3.10.

```bash
git clone https://github.com/rcontreras1337/ML1_ExamenAplicado_Contreras_Ruben.git
cd ML1_ExamenAplicado_Contreras_Ruben
pip install -r requirements.txt
python -m jupyter execute --inplace ML1_ExamenAplicado_Contreras_Ruben.ipynb
```

La ejecución completa tarda cerca de un minuto y medio y vuelve a generar `figures/` y `results/`.
Todos los estimadores usan `random_state=42`, por lo que las métricas se reproducen; solo cambian
los tiempos medidos.

## Estructura del repositorio

```
├── ML1_ExamenAplicado_Contreras_Ruben.ipynb   notebook ejecutado
├── data/train.csv                             dataset
├── figures/                                   19 gráficos (dpi = 150)
├── results/comparacion_modelos.csv            tabla comparativa de modelos (test)
├── results/metricas_train_vs_test.csv         métricas por partición
├── requirements.txt
└── README.md
```

## Declaración de uso de IA generativa

En este trabajo se usó **Claude (Anthropic), a través de Claude Code**, como asistente para
planificar la estructura del análisis, escribir y depurar el código del notebook y redactar y
revisar los textos explicativos. La elección del dataset, las decisiones de análisis y la revisión
de los resultados son responsabilidad del autor.
