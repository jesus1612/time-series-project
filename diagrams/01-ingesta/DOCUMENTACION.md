# Documentación: Ingesta de datos

En esta carpeta, `**PROCESO.txt**` resume en viñetas la política operativa. Aquí los **diagramas** van primero; debajo, **referencias** sobre el umbral del validador. **Política de la app:** la serie de la columna de valores debe estar **completa** (sin NaN) para avanzar; la validación marca fallo hasta que el usuario complete o sustituya los datos.

Importar en [diagrams.net](https://app.diagrams.net/): **Insertar → Avanzado → Mermaid**.

---

## Diagrama 1 — Flujo de extremo a extremo

```mermaid
flowchart TB
  subgraph USUARIO["Usuario"]
    A[Elige archivo CSV o Excel]
  end

  subgraph UI["App Shiny — interfaz"]
    B[Subida de archivo]
    LIM["Comprobar tamaño máx. 500 MB"]
    C[Columna de valores obligatoria]
    D[Columna de fecha opcional]
  end

  subgraph LECTURA["App Shiny — lectura sin TSLib"]
    F["pandas: read_csv / read_excel"]
    G["DataFrame en memoria"]
  end

  subgraph TSLIB_TAB["TSLib — sugerencias sobre el DataFrame"]
    SUG["suggest_datetime_column\nsuggest_numeric_columns\nheurísticas de nombre, dtype y parseo"]
  end

  subgraph SERVICIO["TSLibService"]
    I["convert_to_numeric si aplica"]
    J["DataValidator.validate vector"]
    Z["Exigir vector sin NaN: si falla, mensaje y detener hasta corregir"]
  end

  subgraph TSLIB["TSLib — núcleo"]
    L["DataValidator + modelos: sin NaN ya impuesto por la app; otras reglas (longitud, inf, calidad)"]
    M["Modelos y ACF-PACF sobre serie completa"]
  end

  A --> B
  B --> LIM
  LIM -->|rechazar si excede| X([Notificación error])
  LIM -->|aceptar| F
  F --> G
  G --> SUG
  SUG --> C
  SUG --> D
  C --> H["Extraer serie numérica de la columna elegida"]
  D --> H
  H --> I
  I --> J
  J --> Z
  Z -->|vector completo| L
  L --> M

  style TSLIB fill:#1a1a2e,color:#eee
  style TSLIB_TAB fill:#1a1a2e,color:#eee
  style LECTURA fill:#16213e,color:#eee
```



**Nota.** La **app** lee el archivo (pandas); **TSLib** sugiere columnas sobre el `DataFrame` y valida el vector extraído. El tope de **500 MB** se aplica en la app antes de `read_`*.

---

## Diagrama 1b — Modo CSV grande (ruta local + bloques)

Segundo modo de entrada: el usuario indica la **ruta absoluta** a un `.csv` en la máquina donde corre el servidor Shiny; **no** pasa por el límite de 500 MB del *upload*. La **muestra** (cabecera del archivo) alimenta vista previa y selectores; la **validación dura** de la columna de valores recorre el archivo en **chunks** (`services/chunked_ingestion.py`). El **modelado** usa las **últimas N** observaciones leídas en streaming (no todo el archivo en RAM). Detalle: [docs/INGESTA_DATOS_PESADOS.md](../../docs/INGESTA_DATOS_PESADOS.md).

```mermaid
flowchart TB
  subgraph USUARIO2["Usuario"]
    R[Modo CSV grande y ruta absoluta]
  end
  subgraph UI2["App Shiny"]
    S[Escanear: read_csv nrows muestra]
    COL[Seleccionar columnas]
    V[validate_value_column_by_chunks]
    M[Modelado: cola últimas N filas streaming]
  end
  subgraph DISCO["Disco local"]
    CSV[Archivo CSV]
  end
  R --> S
  CSV --> S
  S --> COL
  COL --> V
  CSV --> V
  V -->|válido| M
  CSV --> M
```

---

## Diagrama 2 — Política de faltantes y validación TSLib

**Flujo en el asistente:** (1) se extrae el vector numérico y la app **exige cero NaN** para seguir; con datos completos, la proporción de faltantes vista por el validador es **0 %**. (2) Con ese vector, **`DataValidator.validate`** aplica longitud mínima, infinitos, métricas de calidad y, en **otros usos de TSLib**, el tamiz del **10 %** sobre vectores que aún pueden incluir NaN (p. ej. scripts). En el asistente, tras (1) el validador recibe un vector **completo** y evalúa **reglas de calidad y reglas duras** además del recuento de faltantes (que aquí queda en 0 %).

```mermaid
flowchart TD
  INICIO([Serie numérica extraída]) --> ANY{¿Algún NaN en el vector?}

  ANY -->|sí| APP_RECHAZO["App: validación no válida — completar la serie o usar otro archivo"]
  ANY -->|no| DV["DataValidator.validate\n(longitud, inf, outliers, quality_report…)\nnota: sin NaN → ratio faltantes = 0 %"]

  DV -->|is_valid = false| RECHAZO["No válida — ver issues del validador"]
  DV -->|is_valid = true| OK["Continuar: exploración / ACF-PACF / modelado"]

  APP_RECHAZO --> FIN_MAL([No continuar])
  RECHAZO --> FIN_MAL

  style APP_RECHAZO fill:#5c1f1f,color:#fff
  style RECHAZO fill:#5c1f1f,color:#fff
```

| Situación | Comportamiento en la app |
|-----------|---------------------------|
| **≥ 1 NaN** en la columna de valores (tras conversión numérica) | Validación **bloqueada**: mensaje para completar la serie; exploración y modelado **cuando** el vector quede completo. |
| **0 NaN** y `DataValidator` devuelve `is_valid` | Flujo **habilitado** (exploración y modelado). |
| **0 NaN** y `DataValidator` devuelve `is_valid = false` | Validación **bloqueada** por reglas duras (p. ej. longitud mínima, infinitos). |
| **> 10 % NaN** (validador TSLib en otros contextos) | El validador marca inválido si supera `DEFAULT_MAX_MISSING_RATIO`; **en el asistente**, la columna ya entra sin NaN, así que esta rama aplica sobre todo a **scripts y librería** fuera de la UI. |


---

## Qué muestra la pantalla (validación automática)

Al elegir **columna de valores** y **columna de fecha** (o «Ninguna») en el paso de carga, la app ejecuta **`validate_data`** en segundo plano. La interfaz **muestra** los **mensajes de reglas duras** traducidos desde `issues` del `DataValidator` (y el mensaje explícito de la app si aún hubiera NaN). Si las librerías emiten avisos durante la validación o el análisis exploratorio, aparecen bajo **Avisos del motor (Python / librerías)** (`validation_report.runtime_warnings`). **`quality_report`** conserva el dict completo del validador (`warnings`, `diagnostics` como tendencia/estacionalidad heurística, etc.) para **contexto exploratorio** y pasos posteriores; **no** se usa para bloquear el tipo de modelo que el usuario elija. La **salida visible** en este paso se apoya en **`issues`** y **`runtime_warnings`**.

---

## Referencias y criterio del 10 %

Little y Rubin (*Statistical Analysis with Missing Data*, 3.ª ed., Wiley, 2019) enfatizan que la inferencia con datos faltantes depende del **mecanismo** (MCAR, MAR, MNAR) y del modelo, más que de un porcentaje fijo universal.

En la práctica aplicada, muchas guías usan un **tamiz** cualitativo: faltantes **moderados por serie** suelen tratarse con métodos sencillos cuando la ausencia no es claramente informativa; por encima de proporciones altas conviene análisis de sensibilidad y métodos más fuertes. Este proyecto adopta **10 %** como valor por defecto (`DEFAULT_MAX_MISSING_RATIO`), alineado con esa práctica habitual y con el código existente, como **referencia operativa** junto al criterio de dominio sobre por qué faltan datos.

## Preprocesado externo

Si la serie tiene huecos, el usuario debe **completarla fuera de la app** (hoja de cálculo, ETL, R/Python) según criterio de negocio. Referencias generales sobre imputación en series: Moritz y Bartz-Beielstein (2017), *The R Journal*, imputeTS; Hyndman y col., paquete **forecast** / `na.interp`.

---

*Código: `tslib.preprocessing.constants`, `column_suggestions`; app: `config_limits.py`, `TSLibService`, `services/chunked_ingestion.py`, `app.py`. Documento de arquitectura pesada: `docs/INGESTA_DATOS_PESADOS.md`. Datasets de prueba: carpeta `sampler/` en la raíz del proyecto TT.*