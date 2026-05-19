# Documento académico — investigación

---

## 1. ¿Qué es el proyecto?

Este repositorio es un **monorepo académico** orientado al **análisis y modelado de series de tiempo** en el marco de un trabajo de titulación. Integra cuatro piezas principales:

1. **TSLib** (`time-series-library/`): librería en Python con modelos **AR, MA, ARMA, ARIMA y SARIMA** implementados con fundamento matemático propio (sin depender de paquetes de ajuste como statsmodels para el núcleo del modelo), validación de datos, métricas, ACF/PACF y una **ruta opcional de cómputo paralelo** con **PySpark** para escenarios con muchas series.
2. **Interfaz web** (`tslib-shiny-app/`): aplicación **Shiny for Python** que actúa como asistente por pasos (carga → exploración → modelo y ejecución → resultados), integración con la capa de servicios de TSLib, visualizaciones, benchmark secuencial vs. paralelo y textos de interfaz en español.
3. **Diagramas y documentación de proceso** (`diagrams/`): material que describe el flujo del proyecto (ingesta, exploración, modelo/ejecución, resultados) para sustento del trabajo escrito.
4. **Sampler** (`sampler/`): generación de **datasets CSV** de prueba para benchmarks y validación de calidad frente a referencias (p. ej. ARIMA vía statsmodels donde aplique).

En conjunto, el proyecto busca **unificar teoría, implementación reproducible y una herramienta usable** para experimentar con series de tiempo y documentar decisiones de diseño e ingeniería.

---

## 2. ¿Cómo se hacen los cálculos matemáticos “propios”?

En TSLib, **“propios”** significa que la **definición del modelo, la construcción de residuos, la verosimilitud y la identificación (ACF/PACF)** están codificadas en el repositorio (`time-series-library/tslib/core/`), sin delegar el ajuste a **statsmodels** ni a otro paquete de ARIMA listo para usar. Sí se apoya en **infraestructura numérica estándar**: **NumPy** (vectores, sumas, diferencias) y **SciPy** (por ejemplo `minimize` con **L-BFGS-B**, límites de parámetros, en algunos sitios `toeplitz` o resolución lineal), que son herramientas genéricas, no un “caja negra” de series de tiempo.

**Estimación de parámetros (AR, MA, ARMA, ARIMA, SARIMA).** El motor común es `MLEOptimizer`: se define la **log-verosimilitud** bajo errores **gaussianos** a partir de los **residuos** del modelo y se **minimiza la log-verosimilitud negativa** con optimización numérica acotada. La fórmula usada es la típica \\(-\\frac{n}{2}\\log(2\\pi) - \\frac{n}{2}\\log\\sigma^2 - \\frac{1}{2\\sigma^2}\\sum_t \\varepsilon_t^2\\) (con salvaguardas numéricas para evitar desbordes). Los residuos \\(\\varepsilon_t\\) se obtienen con un **esquema recursivo** en el tiempo: componente AR con retardos de la serie observada y componente MA con retardos de residuos ya calculados (comentarios en código mencionan algoritmo de innovaciones o filtro de Kalman como refinamiento posible; la implementación actual es explícita y directa en bucle). Para **ARIMA**, la integración estocástica se traduce en **diferencias sucesivas** (`d` veces) antes de aplicar el mismo MLE sobre la serie ya diferenciada. **SARIMA** añade diferenciación estacional `(1−B^m)^D` y polinomios AR/MA en rezagos múltiplos de **m** (`SARIMAProcess` en `tslib/core/sarima.py`).

**Pronósticos y diagnósticos locales.** Por ejemplo, en `ARProcess`, el pronóstico multi-paso sigue la **recursión** del AR con valores observados y luego pronósticos previos; los residuos de ajuste se forman comparando cada observación con la predicción en términos de retardos y parámetros ya estimados.

**ACF y PACF.** Se implementan con **fórmulas explícitas en NumPy**: autocorrelación por covarianzas en retardos; PACF vía recursión tipo **Durbin–Levinson** (documentado en el módulo `acf_pacf.py`), útil para la identificación de órdenes `p` y `q`.

**Criterios y errores estándar.** AIC/BIC se derivan de la log-verosimilitud y el número de parámetros; el cálculo de errores estándar asociado al MLE puede usar aproximaciones numéricas (p. ej. en torno a la curvatura de la verosimilitud); conviene revisar el código concreto de `MLEOptimizer` cuando el trabajo exija precisión teórica sobre inferencia asintótica.

En resumen: los **modelos y la verosimilitud** son construcción del equipo; **SciPy/NumPy** aportan optimización lineal y álgebra, no el modelo ARIMA cerrado de una librería especializada.

---

## 3. ¿Qué nos dicen ACF, PACF, AIC y BIC?

### ACF (función de autocorrelación)

Mide la **correlación lineal** entre la serie en el tiempo \\(t\\) y la misma serie **retrasada** \\(k\\) pasos (tras centrar por la media). Resume **cuánta “memoria”** comparte la serie consigo misma en cada rezago: valores altos en \\(k\\) pequeños indican dependencia de corto plazo; un decaimiento lento sugiere persistencia o necesidad de **diferenciar** (componente integrado); picos periódicos pueden indicar **estacionalidad** (no capturada por un ARIMA simple sin parte estacional).

En la **identificación** de órdenes (enfoque Box–Jenkins, de lectura heurística): un **MA(\\(q\\))** suele mostrar una ACF que **se anula o corta** después del rezago \\(q\\), mientras que la PACF **decae** (cola). Un **AR(\\(p\\))** suele mostrar lo **contrario**: PACF con corte en \\(p\\) y ACF con cola.

### PACF (función de autocorrelación parcial)

Es la correlación entre \\(y_t\\) y \\(y_{t-k}\\) **eliminando** la explicación lineal que ya aportan \\(y_{t-1},\\ldots,y_{t-k+1}\\). Aísla el “efecto directo” del rezago \\(k\\). Por eso es la herramienta típica para **proponer el orden AR** \\(p\\) cuando el gráfico corta tras \\(p\\).

**Advertencia práctica:** en datos finitos y ruidosos, los “cortes” nunca son navaja; se complementa con criterios de información, diagnóstico de residuos y sentido del problema.

### AIC (criterio de información de Akaike)

Compensa **ajuste** (verosimilitud) frente a **complejidad** (número de parámetros). En TSLib, tras el MLE, se usa la forma habitual \\(\\mathrm{AIC} = 2k - 2\\log \\hat{L}\\) (con \\(k\\) parámetros estimados y \\(\\log \\hat{L}\\) la log-verosimilitud maximizada). **Menor AIC** indica mejor compromiso bajo esta penalización. Tiende a favorecer modelos **un poco más grandes** que el BIC si ambos discrepan.

### BIC (criterio de información bayesiano)

Misma idea de penalizar parámetros, pero con penalización **más fuerte** cuando crece el tamaño muestral \\(n\\): \\(\\mathrm{BIC} = k\\log n - 2\\log \\hat{L}\\) (implementación coherente con lo anterior). **Menor BIC** prefiere modelos **más parsimoniosos** en muestras grandes.

### Cómo usarlos juntos

- **ACF/PACF** orientan **qué familia de orden** explorar (\\(p\\), \\(q\\), y si hace falta \\(d\\) vía estacionariedad del nivel o de la serie diferenciada).
- **AIC/BIC** comparan **modelos ya ajustados** con distintos \\((p,d,q)\\) o distintas especificaciones; son especialmente útiles cuando los gráficos no dan una señal clara.

En el código, el optimizador devuelve AIC y BIC junto al ajuste; la selección automática puede combinar reglas por PACF/ACF o búsqueda por AIC según el módulo de selección y el flujo ARIMA.

---

## 4. ¿ACF/PACF y AIC/BIC alimentan la auto-selección o solo son visuales? ¿Y el paralelo?

Hay **varios caminos**; no todo es “un solo botón”.

### TSLib (modelos de alto nivel en la librería)

Si usas **`ARModel`**, **`MAModel`** o **`ARMAModel`** con **`auto_select=True`**, los criterios **sí entran en el algoritmo** (`tslib/models/selection.py`):

- **AR:** por defecto **`AROrderSelector`** con método **`pacf`** (último rezago significativo frente a \\(1.96/\\sqrt{n}\\)); alternativa **`aic`** ajustando varios \\(p\\) y quedándose con el menor AIC.
- **MA:** análogo con **ACF** o **AIC**.
- **ARMA:** sugerencias a partir del **analizador ACF/PACF** y luego **rejilla** de \\((p,q)\\) eligiendo por **AIC o BIC** según el criterio configurado.
- **`ARIMAModel`** en la librería combina **tests de estacionariedad** para \\(d\\), verificación con criterio de información, y el selector ARMA anterior; es un flujo **académico completo dentro de TSLib**.
- **`SARIMAModel`** extiende ese flujo con **\\(D\\)** estacional, ACF/PACF en **m, 2m, 3m** y rejilla \\((p,d,q,P,D,Q,m)\\); la app Shiny usa **TSLib** en la ruta lineal y **`ParallelSARIMAWorkflow`** en Spark.

Es decir: en esos objetos, ACF/PACF/AIC **no son solo dibujos**; condicionan u ordenan la búsqueda de órdenes.

### Aplicación Shiny (asistente principal)

- **Paso de exploración:** `get_exploratory_analysis` calcula ACF/PACF con los mismos calculadores de TSLib, pero para **gráficas y estadísticos descriptivos** en la UI; **no se reinyectan** automáticamente al `fit` del paso de modelo. Sirven para **interpretación humana** y documentación.
- **Flujo ARIMA/AR/MA/ARMA en la app:** la ruta **lineal** de ARIMA usa **statsmodels** con orden fijo o el orden que venga del **workflow paralelo**; `fit_model` **no** expone `auto_select` para ARIMA TSLib (está acotado a orden \\((p,d,q)\\) explícito o al alineado con Spark). Con **auto-selección activada** en la UI, el orden efectivo para la parte lineal sale del objeto **`order_`** del **workflow Spark** cuando el ajuste paralelo termina bien (p. ej. ARIMA \\((1,1,1)\\) como orden inicial de trabajo no sustituye al seleccionado por el workflow si este devuelve `order_`).

### Paralelo (Spark / `ParallelARIMAWorkflow`)

- La elección final de \\((p,d,q)\\) en el workflow usa **metodología por etapas** (ventanas, ranking por **AICc** en selección global, reconciliación con **AIC/BIC** sobre la muestra de ajuste final, según el diseño documentado en el código del workflow).
- El parámetro **`grid_mode`** controla cómo se fijan los **techos** de \\(p\\) y \\(q\\) en la rejilla:
  - **`auto_n`:** límites según reglas de tamaño muestral (valor por defecto cuando la app llama `fit_parallel_arima` **sin** pasar otro modo).
  - **`acf_pacf`:** se llama a **`suggest_p_q_orders`** (`arima_order_suggestion.py`), que usa **ACF con bandas tipo Bartlett** y **PACF con banda \\(z/\\sqrt{n}\\)** sobre la serie **ya diferenciada** \\(d\\) veces, para **acotar** `max_p` y `max_q` antes de la rejilla; eso **sí conecta** ACF/PACF con el tamaño del espacio de búsqueda paralelo.
  - **`manual`:** techos dados por el usuario.

En la **sección Benchmark** de la app, el usuario **sí puede elegir** `grid_mode` (incluido ACF/PACF). En el **wizard principal**, hoy el servicio invoca el paralelo ARIMA con **`grid_mode="auto_n"`** por defecto, así que **las gráficas ACF/PACF del paso exploratorio no cambian solas** el modo `acf_pacf` del workflow: hay que distinguir **exploración visual** vs **benchmark configurado** vs **selectores de la librería** cuando se usa TSLib fuera de la app.

---

## 5. ¿Qué es Apache Spark y cómo lo integramos? (clusters, particiones, paralelismo)

### Qué es Spark (resumen operativo)

**Apache Spark** es un motor de procesamiento de datos pensado para **grandes volúmenes** y **paralelismo**: abstrae el cómputo como operaciones sobre **DataFrames/RDD** que el motor **parte en tareas** y puede ejecutar en **varios núcleos o nodos**. La interfaz en Python se llama **PySpark**; por debajo corre la **JVM**, de ahí el requisito típico de **Java 17+** y `JAVA_HOME` coherente en este proyecto.

Roles habituales: **driver** (coordina y ejecuta parte del código), **executors** (procesan particiones en paralelo en un cluster real). En modo **`local[k]`** o **`local[*]`** no hay cluster físico separado: un solo proceso JVM simula ejecutores y usa **k** (o todos los) núcleos de la máquina local.

### Cómo lo integramos en el monorepo

1. **Dependencia opcional:** `requirements-spark.txt` y documentación en el README; sin PySpark/Java, la librería sigue usable en ruta **lineal** (NumPy / modelos en `tslib.models`).
2. **Módulo `tslib/spark/`:**  
   - **`ensure_spark_session`**: valida que PySpark exista, reutiliza una `SparkSession` activa (`getActiveSession`) o crea una con **`get_or_create_spark_session`**.  
   - **`SparkSessionManager`**: singleton para **no abrir sesiones duplicadas** entre componentes.  
   - **`create_spark_session` / `get_optimized_spark_config`**: fusionan configuración (memoria de driver/ejecutor según orden de magnitud del tamaño de datos, AQE, Kryo, Arrow donde aplica). El workflow ARIMA paralelo fuerza **`spark.sql.execution.arrow.pyspark.enabled=false`** en su sesión propia por compatibilidad con el pipeline de `mapInPandas`.  
   - **Workflows** (`ParallelARIMAWorkflow`, `ParallelSARIMAWorkflow`, `ParallelARWorkflow`, `ParallelMAWorkflow`, `ParallelARMAWorkflow`): implementan la metodología por pasos (ingesta lógica de la serie, rejillas, ventanas, selección, diagnóstico, pronóstico).  
   - **`GenericParallelProcessor`**: API unificada para **muchas series** en un DataFrame Spark (`group_col` + `value_col`).
3. **Aplicación Shiny:** el servicio llama a estos workflows cuando se elige la ruta paralela; el resultado (`order_`, parámetros, pronóstico) se alinea después con **statsmodels** en la ruta lineal de la app, según el diseño actual.

### “Distribución de clusters” en la práctica de este código

El repositorio **no aprovisiona** un cluster Kubernetes ni YARN: asume que quien despliega puede pasar **`master`** (por ejemplo `local[8]`, `yarn`, `k8s://…`) o una **`SparkSession` ya creada** contra su infraestructura. Por omisión, si no se pasa `master`, Spark usa su **default del entorno** (muchas veces equivalente a procesamiento local).

**Paralelismo dentro de `ParallelARIMAWorkflow` (una serie, muchas tareas):**  
- Se construye una tabla de **tareas** = producto **ventanas deslizantes** × **combinaciones (p,d,q)**.  
- Se hace `createDataFrame` y **`repartition(num_partitions)`** con  
  `num_partitions = max(1, min(n_tareas, sparkContext.defaultParallelism))`.  
  Así el grado de paralelismo queda acotado por el **número de tareas** y por **`defaultParallelism`** (en local suele alinearse con **núcleos disponibles**).  
- Cada partición procesa lotes con **`mapInPandas`**: dentro del ejecutor se corre código Python que vuelve a llamar a **`ARIMAProcess`** (MLE en worker, con `n_jobs=1` para no anidar paralelismo).

**Paralelismo multi-serie (`GenericParallelProcessor`):**  
- **`groupBy('_group_id').applyInPandas`**: cada **grupo** (cada `series_id`) se procesa en un worker como un **mini-batch pandas**; el paralelismo es entre **series**, no entre miles de ajustes de la misma serie.

### Lectura para el documento de titulación

Para un tribunal: Spark aquí sirve como **motor de orquestación y escalado horizontal opcional**; el **modelo estadístico** sigue siendo el de TSLib en los ejecutores. La “distribución” concreta es **particiones Spark** determinadas por `repartition` / `groupBy`, no un inventario de nodos fijo en el código: eso depende del **modo de despliegue** (`local[*]` vs cluster gestionado) que configure el usuario o la plataforma.

---

## 6. Particiones: “equitativo” vs “shuffle”, y qué decide el código vs el despliegue

### Las dos ideas que suelen confundirse

En el proyecto aparecen sobre todo **dos mecanismos distintos de Spark** (no son dos funciones nuestras con nombres propios, sino APIs del motor):

1. **`RDD.parallelize(colección, numSlices)`** (p. ej. en `SparkACFCalculator`: `parallelize(lags)`): Spark **reparte la colección en segmentos contiguos** de tamaño parecido (una división **determinista** por posición en la lista). Es el patrón “**troceo el trabajo en K bloques ordenados**”.

2. **`DataFrame.repartition(N)`** (en los workflows ARIMA/AR/MA/ARMA tras `createDataFrame` de tareas): provoca un **shuffle** y Spark vuelve a **redistribuir filas** entre **N** particiones usando su particionador por defecto (en la práctica habitual de Spark SQL, un esquema tipo **round-robin** sobre el shuffle para **balancear** el número de filas por partición). Eso **no** preserva el orden físico “las primeras filas van a la partición 0”; lo que busca el motor es **carga equilibrada** entre hilos/ejecutores. A veces se describe coloquialmente como “aleatorio” porque **ya no ves un bloque contiguo del DataFrame original por partición**, pero **no es un `random.shuffle`** de filas: es el algoritmo determinista del particionador de Spark.

En los workflows, **N** se fija explícitamente como  
`N = max(1, min(número_de_tareas, sparkContext.defaultParallelism))`  
(es el mismo patrón en ajuste por ventanas, backtest y diagnóstico de residuos donde aplica).

### Qué significa “lo decide quien despliega” (matiz)

- **Lo que sí está en nuestro código:** la **fórmula** para **N** (mínimo entre cantidad de tareas y `defaultParallelism`) y el uso de **`repartition(N)`** + **`mapInPandas`**. Nadie externo reescribe esa expresión al correr la app.
- **Lo que depende del entorno de ejecución:** el valor numérico de **`defaultParallelism`** (y la existencia real de tantos slots paralelos útiles): en **`local[k]`** suele ligarse a **k** núcleos; en **YARN/K8s** lo fijan **número de executors × cores por executor** y la configuración del cluster. También memoria (`spark.executor.memory`, etc.) y si el cluster está compartido. Es decir: **nosotros no escribimos “8 nodos”** en el repositorio; **Spark** calcula `defaultParallelism` a partir de la **topología que quien despliega** ya levantó.

### Ajuste adaptativo (Spark, no nuestro bucle)

En la configuración por defecto a menudo está **`spark.sql.adaptive.enabled`** y **`coalescePartitions`**: después de shuffles, el motor puede **fusionar particiones pequeñas** en tiempo de ejecución. Eso es una **segunda capa** de redistribución hecha por **AQE** de Spark, no por una segunda función explícita en nuestro código de negocio.

### Resumen en una frase

**Nosotros** fijamos **cuántas particiones** pedimos y **qué operación** usamos (`repartition` vs `parallelize`); **Spark y el cluster** determinan **cuánto paralelismo real** hay y **cómo** reparten filas dentro del shuffle para balancear carga.

---

## 7. ¿Por qué usamos `parallelize` y `repartition`?

No es redundancia: responden a **problemas distintos** y a **APIs distintas** dentro de Spark.

### `parallelize` (RDD)

Aparece sobre todo en rutas tipo **`SparkACFCalculator`**: la unidad de trabajo es una **lista pequeña de enteros** (lags \\(0\\ldots K\\)). Ahí conviene un **RDD de una dimensión simple**: `parallelize(lags)` y un **`.map`** por lag que, dentro, hace joins/agregaciones sobre el **mismo** `DataFrame` Spark de la serie. Es natural para “**muchos cálculos independientes** sobre la misma estructura grande”, sin tener que materializar antes una tabla gigante de tareas con filas duplicadas de la serie.

### `repartition` (DataFrame) + `mapInPandas`

En **`ParallelARIMAWorkflow`** (y AR/MA/ARMA paralelos) la unidad de trabajo es una **fila rica por tarea**: `window_id`, arreglo `window_data`, \\(p,d,q\\), etc. Eso ya vive como **`createDataFrame`** en el ecosistema **SQL/DataFrame**. Ahí **`repartition(N)`** alinea el número de particiones con **`defaultParallelism`** y **`mapInPandas`** encaja con el patrón “**procesa lotes pandas por partición**” que usamos para invocar **`ARIMAProcess`** en el worker. El RDD `parallelize` no encajaría tan directo sin serializar a mano estructuras anidadas que el DataFrame ya modela con **schema** explícito.

### En una frase

**`parallelize`**: paralelismo **liviano y enumerativo** (lags, listas cortas). **`repartition` + DataFrame**: paralelismo **tabular** (miles de ajustes con payload por fila) y **integración** con `mapInPandas` y el resto del pipeline Spark SQL del workflow.

---

## 8. ¿En qué ayuda Spark aquí? Serie “de 2 GB” y límites reales del proyecto

### Dónde está el valor de Spark en **este** monorepo

Spark **no sustituye** la necesidad de tener la serie en memoria para un MLE clásico sobre **toda** la trayectoria: cada `ARIMAProcess.fit` en el workflow sigue operando sobre un **arreglo NumPy** de la ventana o serie de trabajo. El aporte de Spark es principalmente:

1. **Paralelizar muchos ajustes independientes** — rejilla \\((p,d,q)\\) × **ventanas deslizantes**: cada fila-tarea lleva una copia serializada de los datos de esa ventana y un worker ejecuta el MLE. El cuello de CPU “probar miles de modelos” se reparte en el cluster o en varios núcleos locales.
2. **Muchas series a la vez** — `GenericParallelProcessor` con `groupBy` + `applyInPandas`: el valor es **escalar en el número de grupos** (identificadores de serie), no en partir una sola serie en mil particiones para un solo ajuste.
3. **Rutas opcionales Spark para ACF** (`SparkACFCalculator`) — paralelizar por **lag** cuando la serie ya está como DataFrame Spark y \\(n\\) es muy grande; útil sobre todo si el pipeline mantiene la serie distribuida, no como un único vector gigante solo en el driver.

### Qué pasaría con un **archivo CSV de ~2 GB** en la app Shiny

- **Subida por navegador:** límite **`MAX_UPLOAD_FILE_BYTES`** (500 MiB en `config_limits.py`): un archivo de 2 GB **no** pasaría por upload típico.
- **Modo “CSV grande” / ruta local:** límite **`HEAVY_LOCAL_FILE_MAX_BYTES`** (20 GiB): un archivo de 2 GB **sí puede** ser aceptable por tamaño si se usa la ruta local documentada.
- **Validación:** `validate_value_column_by_chunks` **lee el CSV en bloques** (`chunksize` por defecto 100 000 filas): no carga el archivo completo en un solo `DataFrame` de pandas; acumula conteos, detecta NaN/inf y arma un reporte con una **muestra pequeña** para diagnósticos.
- **Modelado (lo crítico):** no se intenta cargar **toda** la serie en RAM como `float64`. Para `data_source_mode == "local_csv"`, el ajuste usa **`load_value_column_tail`**: streaming por chunks pero conservando solo la **cola** de las últimas **`heavy_modeling_rows`** observaciones finitas (por defecto 50 000; el UI permite subir hasta un tope de **5 000 000** en el código de la app). Es decir: un CSV de 2 GB se **escanea** desde disco, pero el vector que llega a TSLib/Spark tiene **como mucho ese tope** de puntos (orden de decenas de MiB en el peor caso de 5M `float64`), no 2 GB de array denso.

Conclusión honesta: **la estrategia de “2 GB” en este proyecto es ingestión por chunks + ventana de cola para el modelo**, no “Spark reparte los 2 GB entre nodos y un solo ARIMA ve todos los puntos a la vez”.

### Si alguien quisiera modelar **realmente** cientos de millones de puntos en un solo ARIMA

Eso exigiría otra arquitectura (muestreo, agregación temporal, modelos en streaming, o inferencia distribuida distinta al MLE ventana-a-ventana actual). **No** es lo que resuelve hoy el `ParallelARIMAWorkflow` sobre una única serie ultra larga materializada en el driver.

### Resumen

| Problema | Mecanismo en el proyecto |
|----------|---------------------------|
| Archivo enorme en disco | CSV por **chunks** + validación incremental |
| No explotar RAM del servidor | **Cola** (`tail_max`) para el vector que se ajusta |
| Muchos ajustes / muchas series | **Spark** (`repartition` + `mapInPandas`, o `applyInPandas` por grupo) |

**Spark** aporta **paralelismo de cómputo** sobre muchas tareas o muchas series; **ingesta pesada** en la app está resuelta con **streaming pandas y cola**, acotada por `config_limits.py` y los parámetros de `chunked_ingestion.py`.

---

## 9. ¿Qué son los “chunks”? ¿Spark divide el trabajo si la ruta local es de ~20 GiB?

### Chunks (en este proyecto)

Un **chunk** es un **bloque de filas** del CSV que se lee de disco en una sola operación, sin cargar el archivo completo en memoria. En código se usa el lector iterativo de pandas: `pd.read_csv(..., chunksize=DEFAULT_CHUNKSIZE)` con **`DEFAULT_CHUNKSIZE = 100_000`** filas (`chunked_ingestion.py`).

- En **validación** (`validate_value_column_by_chunks`): por cada chunk se revisa la columna de valores (coerción numérica, NaN, inf), se incrementan contadores y, para diagnósticos, se acumula solo una **muestra acotada** de puntos.
- En **carga para modelar** (`load_value_column_tail`): también se avanza **chunk a chunk**, pero la memoria acotada es un **`deque`** que solo conserva las últimas **`tail_max`** observaciones finitas; el resto del histórico se **descarta** al pasar el bloque.

Es decir: “chunk” = **ventana de lectura sobre el disco**, no un concepto de Spark en esa ruta.

### Archivo local de hasta 20 GiB y Spark

El límite **`HEAVY_LOCAL_FILE_MAX_BYTES = 20 * 1024³`** autoriza que el **archivo** pese hasta ~20 GiB, pero:

1. **Quien recorre el archivo** en modo CSV grande es **pandas en el proceso del driver** (lectura por chunks). **Spark no** está leyendo ni particionando ese CSV línea a línea en el flujo actual de la app.
2. **Cuando arranca el workflow Spark** (p. ej. `ParallelARIMAWorkflow`), la entrada ya es un **`numpy.ndarray`** con la **cola** de la serie (como mucho `heavy_modeling_rows` puntos). Spark **divide el trabajo** entre tareas del tipo “ajusta este \\((p,d,q)\\) en esta ventana”, **no** divide “los 20 GiB de filas del CSV” entre executors.

Por tanto: **no** — pasar una ruta local de 20 GiB **no** implica que Spark haga la partición del archivo gigante; implica que puedes **validar y escanear** un archivo grande por chunks en el driver y luego Spark paraleliza **la rejilla de modelos** sobre la **serie de trabajo ya reducida** (cola + ventanas internas del workflow sobre esa cola).

### Aclaración: ¿Spark “arma” el archivo a partir de los chunks?

**No.** Cada chunk se carga **temporalmente en la RAM del driver** solo mientras **pandas** lo procesa (validar o empujar valores al `deque` de la cola). Al terminar de iterar ese bloque, ese `DataFrame`/`chunk` deja de ser necesario y la memoria puede liberarse; no se envía a Spark para que Spark **reconstruya** el CSV.

**Spark** entra **después**: recibe un **único arreglo NumPy** ya armado (la cola) y construye **otro** objeto —el DataFrame de **tareas** (ventanas × combinaciones)— para paralelizar **ajustes**, no para reensamblar el archivo por chunks.

Si en el futuro se quisiera que **Spark** leyera y particionara el CSV nativamente (`spark.read.csv` + particiones), sería otro diseño de ingestión; **no** es el que describe `chunked_ingestion.py` hoy.

---

## 10. ¿Cómo evitamos que se “muera” la RAM?

Estrategias **concretas** en el proyecto (complementarias):

1. **Lectura por chunks del CSV** — Nunca `read_csv` del archivo entero de golpe en la ruta pesada; solo un chunk (~100 000 filas) vive en RAM del driver a la vez.
2. **Validación sin materializar toda la serie** — Se acumulan **conteos** (filas, NaN, inf) y una **muestra diagnóstica acotada** (`DIAGNOSTIC_SAMPLE_CAP`, p. ej. 8000 puntos) para pasar por `DataValidator`, no el histórico completo.
3. **Cola acotada para el modelo** — `load_value_column_tail` usa un `deque(maxlen=tail_max)`: la RAM del vector que se va a ajustar crece como mucho con **`heavy_modeling_rows`** (en la app acotado entre 1000 y 5 000 000). El archivo puede ser enorme en disco; el **array de trabajo** no.
4. **Límites de producto** — Tamaño máximo de **subida** por navegador (`MAX_UPLOAD_FILE_BYTES`); tamaño máximo de archivo en modo local (`HEAVY_LOCAL_FILE_MAX_BYTES`) para no prometer uso ilimitado sin política.
5. **Spark y memoria de JVM** — Configuración típica de driver/ejecutor (`get_optimized_spark_config`, valores en `core.py`) según orden de magnitud del tamaño declarado; el workflow desactiva Arrow en un punto para estabilidad. Aun así, **Spark no sustituye** el punto 3: si `tail_max` es enorme, el driver y los workers siguen recibiendo **copias** de ventanas en las filas del DataFrame de tareas — conviene **tail razonable** y RAM física suficiente para la fase de ajuste.

**Caveat:** un archivo de decenas de GiB **sí** implica mucho **I/O** y tiempo de escaneo en el driver; lo que se protege es **no** reservar un arreglo denso del tamaño del archivo completo para un solo vector de modelado.

---

## 11. ¿“Solo la cola” implica que los modelos no ven todo el archivo?

**En el modo CSV grande / ruta local (`local_csv`), sí:** el ajuste (TSLib, Spark, statsmodels en la app) opera sobre el **vector de la cola** de longitud ≤ `heavy_modeling_rows`. Las observaciones **más antiguas** del archivo **no entran** al MLE ni al pronóstico de esa ruta; solo se usaron al escanear para validación y para “despedir” valores que ya salieron del `deque`.

Eso es un **compromiso explícito**: se prioriza **viabilidad de RAM y tiempo** frente a un ARIMA clásico sobre **toda** la trayectoria de un CSV de decenas de GiB (lo cual sería otro problema estadístico y de sistemas).

**En cambio**, en modo **subida** (`upload`) con un archivo que cabe bajo el límite de subida, la columna completa cargada en memoria **sí** es la que se modela (no aplica `load_value_column_tail`). Ahí “todo” = todo lo que el usuario pudo subir, no necesariamente un archivo de 20 GiB.

Para el trabajo escrito conviene dejar claro: **alcance del modelo = ventana de trabajo en RAM**, que en CSV pesado es la **cola reciente**, no el historial completo en disco.
