# Ingesta de datos pesados y arquitectura (Shiny + TSLib + Spark)

Este documento describe cómo la aplicación **tslib-shiny-app** maneja los datos hoy, el **modo CSV grande por ruta local con validación por chunks**, y qué implicaría un **despliegue** o un pipeline verdaderamente escalable.

---

## 1. Comportamiento histórico: subida por formulario

- El usuario sube un archivo con el widget `file_upload`.
- Shiny guarda una copia en un **archivo temporal** (`datapath`); no es la ruta original del usuario.
- La app aplica un tope de **500 MB** (`tslib-shiny-app/config_limits.py`, `MAX_UPLOAD_FILE_BYTES`) **antes** de llamar a pandas.
- Se ejecuta **`pd.read_csv` / `pd.read_excel` sobre el archivo completo** y el resultado vive en memoria en un `reactive.Value` (`uploaded_dataframe`).
- La validación y la exploración operan sobre ese `DataFrame` (y la columna de valores como vector).

**Consecuencia:** el tamaño máximo práctico lo fijan RAM del proceso y el límite de 500 MB del producto, no Spark.

---

## 2. Modo nuevo: CSV grande por ruta local (validación por chunks)

**Objetivo:** permitir archivos que **no caben** o **no deben** cargarse enteros en un solo `DataFrame` en el proceso Shiny.

### Flujo

1. El usuario elige el modo **“CSV grande — ruta local”** e introduce la **ruta absoluta** de un `.csv` en la máquina donde corre el servidor Shiny.
2. **Escanear:** se lee solo una **muestra** (primeras filas) para vista previa y sugerencia de columnas; **no** se materializa el archivo completo.
3. Tras elegir columnas, la **validación dura** recorre el CSV en **bloques** (`chunksize` configurable en código) y acumula:
   - número total de filas;
   - conteo de NaN y de infinitos en la columna de valores (tras la misma coerción numérica que usa la app);
   - cumplimiento de longitud mínima (`DEFAULT_MIN_SERIES_LENGTH` en TSLib);
   - un subconjunto de valores para pasar por `DataValidator` (diagnósticos/heurísticas sobre una muestra).
4. **Política de la app (igual que en subida):** la columna de valores debe quedar **sin NaN** tras la conversión numérica; si hay un solo NaN, la validación falla.
5. **Exploración (ACF/PACF):** en este modo se calcula sobre la **muestra en memoria** (primeras filas leídas al escanear), no sobre toda la serie en disco. Esto debe interpretarse como **exploración aproximada**.
6. **Modelado:** el ajuste lineal y el workflow Spark siguen esperando un vector 1D en el driver. Para no cargar toda la serie, la app toma las **últimas N observaciones** de la columna de valores (N configurable en la UI, p. ej. 50 000), leyendo el archivo en streaming y conservando solo una ventana final. El log de ejecución indica este modo.

### Archivos relevantes

- `tslib-shiny-app/services/chunked_ingestion.py` — inspección, validación por chunks, lectura de cola para modelado.
- `tslib-shiny-app/features/upload/ui.py` — selector de modo y controles de ruta.
- `tslib-shiny-app/app.py` — estado (`data_source_mode`, `data_path`, `chunk_validation_report`, `heavy_modeling_rows`) y ramificación en validación/ejecución.

---

## 3. Spark: qué paraleliza y qué no (en este proyecto)

### Qué hace Spark aquí

En los workflows paralelos de TSLib (p. ej. `ParallelARIMAWorkflow`, AR/MA/ARMA), Spark suele usarse para **paralelizar muchas tareas de ajuste** (rejillas, ventanas, etc.) sobre datos que ya fueron preparados en el **driver** (proceso Python donde corre Shiny). Es decir: **acelera el cómputo del modelado**, no sustituye por sí solo una ingesta distribuida de un CSV gigante desde la UI.

### Por qué un CSV enorme aún puede “matar memoria” en el driver

- Si la serie completa se convierte a un único `numpy.ndarray` o `pandas.Series` en el driver antes de Spark, **esa copia vive en RAM del proceso Shiny**.
- Los resultados agregados (`collect`, `toPandas`) también vuelven al driver.
- El modo por **ruta + chunks** reduce RAM en **ingesta y validación** y acota el vector pasado al modelado a las **últimas N** filas; no elimina por completo la necesidad de diseñar pipelines distribuidos para series únicas extremadamente largas si se requiere usar **todas** las observaciones en un solo ajuste.

### Spark “en tu computadora”

En modo local, Spark suele ejecutar **executors en el mismo host** (procesos worker/JVM separados del proceso Python). Sigue habiendo límites de RAM y CPU compartidos entre el driver Shiny, la JVM y el sistema operativo.

---

## 4. Si se desplegara en red (recomendaciones)

1. **No depender de subir archivos de muchos GB por el formulario** como camino principal: timeouts, proxies y límites del servidor suelen ser el primer cuello.
2. **Ingesta desacoplada:** el dataset vive en almacenamiento compartido o objeto (S3, MinIO, HDFS, tablas Delta/Parquet, etc.); la UI o la API registra **identificador o ruta controlada** y lanza un job.
3. **Validación asíncrona:** jobs de perfilado/validación por chunks con barra de progreso o notificación al terminar.
4. **Seguridad:** en modo “ruta local”, restringir a directorios permitidos (sandbox); en despliegue, evitar rutas arbitrarias del cliente y usar identidades de servicio.
5. **Formato:** para datos masivos, preferir **columnar particionado** (Parquet) y lectura nativa en Spark frente a un único CSV monolítico.

---

## 5. Resumen para defensa

| Aspecto | Subida clásica | CSV grande (ruta + chunks) |
|--------|----------------|----------------------------|
| Límite práctico | 500 MB (config) + RAM | Tamaño en disco limitado por tiempo de lectura y política de N en modelado |
| RAM en ingesta | DataFrame completo | Muestra + lectura por bloques |
| Validación columna valores | Vector completo en memoria | Pasada completa por chunks |
| Exploración ACF/PACF | Serie en memoria | Muestra (aproximación) |
| Modelado | Serie en memoria | Ventana final de N puntos (streaming) |

El **objetivo paralelo del proyecto** (Spark en TSLib) sigue siendo coherente: paraleliza el **modelado**; la **ingesta pesada** requiere decisiones explícitas (chunks, ruta, ventana, o futura lectura distribuida) que la demo Shiny acota según el modo elegido.
