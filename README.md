# Análisis de Rendimiento e Impacto en Cancha — NBA 2024/25

Este es una entrega para la electiva 1 (Ciencia de Datos). Consta de un Tablero interactivo desarrollado en Python con **Solara** y desplegado mediante **Docker** para analizar qué métricas estadísticas individuales determinan un **impacto positivo neto en el marcador (`+/- > 0`)** durante la temporada 2024-2025 de la NBA.

## Estructura del Repositorio
- `app.py`: Aplicación web interactiva (Solara)
- `nba_dailyleaders_full_24_25.csv`: Dataset original NBA 24/25
- `datos_proyecto.csv`: Dataset limpio y procesado generado por el notebook
- `resultado_proyecto.csv`: Resultados de importancia de variables del modelo
- `modelo_nba_24_25.joblib`: Modelo Random Forest entrenado
- `requirements.txt`: Dependencias de Python
- `Dockerfile`: Configuración de contenedor para despliegue en Render
- `Cd2026 Final_NBA_24-25.ipynb`: Notebook completo de análisis y modelado
______________________________________________________________________________________________________________________________________________________________
# 🏀 Análisis Predictivo y Exploratorio del Impacto en Cancha — NBA (Temporada 2024/25)

## Pregunta y decisión
- **Pregunta:** ¿Qué perfil de rendimiento individual (eficiencia de tiro, generación de juego, dominio del rebote o impacto defensivo) explica realmente que un jugador tenga un impacto positivo neto en el marcador (`+/- > 0`) y contribuya a la victoria de su equipo (`W`), y cómo varía este impacto entre jugadores de rol y estrellas con alto volumen de minutos?
- **Decisión:** Priorizar la **eficiencia de tiro (`TS%`)** por encima del volumen bruto de puntos y evaluar los minutos de rotación mediante un modelo predictivo (`Random Forest`) y un tablero interactivo en Solara, permitiendo a cuerpos técnicos o analistas filtrar qué perfiles de rendimiento sostienen parciales ganadores en temporada regular y playoffs.

---

## Datos
- **Fuente:** Dataset público de registros individuales por partido (*Daily Leaders*) de la temporada 2024-2025 de la NBA (`nba_dailyleaders_full_24_25.csv`), recopilado a partir de estadísticas oficiales de *box score* de Basketball-Reference / Kaggle.
- **Dimensiones:** `28,265` filas y `27` columnas originales antes de la limpieza, quedando **`25,699` filas válidas** tras aplicar los filtros de participación mínima y **`41` columnas** tras la ingeniería de características.
- **Fecha de obtención:** `29 de Octubre de 2026`.
- **Enlace y licencia:** Dataset de acceso público disponible en [Kaggle — NBA Player Stats Season 24/25](https://www.kaggle.com/datasets/eduardopalmieri/nba-player-stats-season-2425), distribuido bajo licencia pública abierta para fines académicos y de análisis de datos (CC0 / uso educativo no comercial).

---

## Limpieza
Durante el preprocesamiento del archivo `nba_dailyleaders_full_24_25.csv` se resolvieron los siguientes problemas de calidad:
- **Registros duplicados:** Se detectaron entradas repetidas para un mismo jugador, equipo, rival y fecha; se eliminaron conservando la primera aparición mediante `drop_duplicates(subset=["Player", "Tm", "Opp", "Date"])`.
- **Valores nulos en porcentajes de tiro:** Las columnas `FG%`, `3P%` y `FT%` presentaban valores `NaN` cuando un jugador no registraba intentos en esa categoría (`0/0`); se imputaron con `0.0` para evitar divisiones por cero y pérdida de registros válidos.
- **Registros sin diferencial de marcador:** Se descartaron las filas con valores nulos en la variable objetivo `+/-` mediante `dropna(subset=["+/-"])`, ya que sin esta etiqueta no es posible entrenar ni evaluar el modelo supervisado.
- **Participación marginal / ruido estadístico:** Se excluyeron actuaciones con menos de 5 minutos jugados (`MP_min < 5.0`), dado que apariciones breves en cierre de partido (*garbage time*) generan porcentajes extremos (`100%` o `0%` en un solo tiro) que distorsionan el análisis.
- **Columna sin nombre de localía (`Unnamed: 3`):** Se transformó en la variable binaria limpia `Is_Home` (`1` = Local, `0` = Visitante, detectando el símbolo `@`) y se eliminó la columna residual.

---

## Modelo y evaluación
- **Línea base (Baseline):** Modelo `DummyClassifier(strategy="most_frequent")`, que predice siempre la clase mayoritaria sin analizar las estadísticas individuales del partido.
- **Modelo principal:** `RandomForestClassifier`, elegido por su capacidad para capturar relaciones no lineales entre eficiencia de tiro, minutos, creación de juego y defensa, además de permitir extraer la importancia relativa de cada variable (`feature_importances_`).
- **Métrica de evaluación y justificación:** Se utiliza **F1-Score** (acompañado de *Accuracy* y *ROC-AUC*) porque equilibra precisión y exhaustividad (*precision* y *recall*), penalizando tanto falsos positivos como falsos negativos y evitando que un modelo parezca bueno simplemente acertando la clase más frecuente.
- **Resultados en conjunto de prueba (`test`):** *(Reemplazar con tus métricas exactas de evaluación, ej.: Línea base F1 = `0.66` / Accuracy = `50.4%` vs. Random Forest F1 = `0.74` / Accuracy = `73.8%`)*.
- **Variables más influyentes (`feature_importances_`):**
  1. **Eficiencia de Tiro (`TS%`):** `23.96%`
  2. **Minutos Jugados (`MP`):** `13.69%`
  3. **Puntos Anotados (`PTS`):** `11.74%`
  4. **Rebotes Defensivos (`DRB`):** `9.46%`
  5. **Asistencias (`AST`):** `9.35%`
  6. **Pérdidas de Balón (`TOV`):** `6.94%`

---

## Limitaciones
- **Dependencia del contexto colectivo:** El indicador `+/-` refleja el diferencial del equipo mientras el jugador está en cancha; un jugador puede tener gran eficiencia individual y aun así registrar `+/-` negativo si compartió quinteto con una rotación desfavorable.
- **Ausencia de datos espaciales y tracking:** El dataset contiene estadísticas tradicionales de *box score*, sin métricas de distancia recorrida, marcas defensivas individuales o calidad de tiros contestados.
- **Exclusión de cierres puntuales:** Al filtrar actuaciones menores a 5 minutos (`MP_min >= 5.0`), quedan fuera especialistas que entran únicamente para una posesión defensiva o un tiro libre final.

---

## Cómo correrlo
1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/Phillipbyte/An-lisis-NBA-temporada-24-25.git](https://github.com/Phillipbyte/An-lisis-NBA-temporada-24-25.git)
   cd An-lisis-NBA-temporada-24-25

---

# Explicación de mi código (fragmentos)

1. Partición train/test
   
`from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)`

Este fragmento divide los datos en un 80% para entrenamiento (X_train, y_train) y un 20% para evaluación (X_test, y_test), conservando la proporción original de clases mediante stratify=y y fijando random_state=42 para que los resultados sean reproducibles. La separación se ejecuta antes de aplicar transformaciones estadísticas como escalado o imputaciones basadas en promedios para evitar la fuga de datos (data leakage). Si se preprocesara toda la tabla antes de dividir, la información estadística del conjunto de prueba contaminaría el entrenamiento y produciría métricas optimistas e irreales. De esta manera, X_test actúa como una simulación limpia de partidos futuros nunca vistos por el modelo.

2. Línea base
   
`from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, accuracy_score`

`baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
y_pred_base = baseline.predict(X_test)`

`modelo_rf = RandomForestClassifier(n_estimators=200, random_state=42)
modelo_rf.fit(X_train, y_train)
y_pred_rf = modelo_rf.predict(X_test)`

Primero se entrena un DummyClassifier con la estrategia most_frequent, el cual funciona como referencia mínima al predecir siempre la clase mayoritaria sin usar las estadísticas del partido. A continuación, se entrena un RandomForestClassifier con 200 árboles de decisión sobre X_train para capturar patrones reales entre eficiencia de tiro, minutos, asistencias y pérdidas. Finalmente, ambos modelos realizan predicciones sobre el mismo conjunto X_test para comparar sus puntajes de f1_score y accuracy_score. Esta comparación demuestra objetivamente cuánto valor predictivo aportan las variables construidas frente a una predicción trivial por azar o frecuencia.

3. app.py y rango en los Datos

`df_f = df_base.copy()
    if fase_sel.value != "Todas":
        df_f = df_f[df_f["Fase_Temporada"] == fase_sel.value]
    if rol_sel.value != "Todos":
        df_f = df_f[df_f["Rol_Minutos"] == rol_sel.value]
    if condicion_sel.value != "Todas":
        df_f = df_f[df_f["Condicion"] == condicion_sel.value]
    if equipo_sel.value != "Todos":
        df_f = df_f[df_f["Tm"] == equipo_sel.value]`

  `if len(df_f) == 0:
        solara.Warning("No hay registros que coincidan con la combinación de filtros seleccionada.")
        return`

Este bloque no lo agregue al proyecto, ya que quise probar algo diferente y que se vea mucho más estético con el trabajo, así que el código presentado es una suposición.
El bloque parte de una copia del DataFrame base (df_base.copy()) para no alterar los datos originales cargados en caché cada vez que cambia un filtro. De forma secuencial, evalúa el valor activo de cada selector reactivo (fase_sel, rol_sel, condicion_sel, equipo_sel) y va filtrando las filas de df_f únicamente cuando el usuario elige una categoría específica distinta de "Todas" o "Todos". Inmediatamente después, la validación if len(df_f) == 0: protege la aplicación cuando una combinación de filtros no arroja resultados (por ejemplo, filtrar Play-In / Playoffs en un equipo eliminado en temporada regular), mostrando una alerta con solara.Warning y cortando la ejecución con return para evitar errores de división por cero o gráficos vacíos.
        
---

## Cambio concreto propuesto para el tablero (app.py)
**Cambio propuesto:** Añadir un control deslizante interactivo de minutos mínimos jugados (min_minutos) en la barra lateral para filtrar actuaciones según un umbral personalizado entre 5 y 40 minutos.

**Líneas exactas de app.py que se modificarían:**

- Línea 86 (Sección 2 - Estados reactivos): Declarar el estado min_minutos = solara.reactive(5) junto a equipo_sel.
- Líneas 125–129 (Barra lateral with solara.Sidebar():): Insertar solara.SliderInt(label="Minutos mínimos jugados", value=min_minutos, min=5, max=40) debajo del selector de equipo.
- Línea 146 (Aplicación de filtros): Agregar la condición df_f = df_f[df_f["MP_min"] >= min_minutos.value] justo antes de la verificación if len(df_f) == 0:.

---

## Notas
**¿Se usó IA?** 
*Por último, como se denotaba en todos los notebooks, hay que especificar en que partes se usó inteligencia artificial. EN este caso para este proyecto final, se utilizó para realizar un proceso más detallado de machine learning, ya que, es necesario realizar un análisis profundo cuando se trata de estos temas (según la investigación previa a la nba que hice autónomamente). Para un equipo, analistas o entrenadores (entre otros), es vital no solo ver algo superficial, necesitan datos reales e importantes.
Al igual, se utilizó también en el app.py, para generar un ambiente más adecuado y completo para el usuario que "recibirá" la información.*
