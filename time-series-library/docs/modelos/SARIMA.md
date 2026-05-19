# Modelo SARIMA — ARIMA estacional

## Definición

**SARIMA(p,d,q)×(P,D,Q)_m** extiende ARIMA con componentes estacionales de periodo **m**:

\[
\Phi_P(B^m)\,\phi_p(B)\,(1-B)^d(1-B^m)^D y_t = \Theta_Q(B^m)\,\theta_q(B)\,\varepsilon_t
\]

Donde \(\phi_p(B)\), \(\theta_q(B)\) son polinomios AR/MA no estacionales y \(\Phi_P\), \(\Theta_Q\) actúan en rezagos **múltiplos de m**.

## Identificación (diagrama del proyecto)

1. **Estacionariedad no estacional:** bucle ADF/KPSS → orden **d** (igual que ARIMA).
2. **Estacionariedad estacional:** bucle ADF/KPSS sobre diferencias estacionales → orden **D**.
3. **ACF/PACF no estacional** en la serie diferenciada (d,D) → rangos **p**, **q**.
4. **ACF/PACF en rezagos m, 2m, 3m** → rangos **P**, **Q**.
5. Rejilla \((p,d,q,P,D,Q,m)\) → MLE por ventana (Spark) → selección AICc + reconciliación muestra completa.
6. Diagnóstico de residuos **normales y estacionales** (subserie cada m pasos).
7. Mini-grid local y pronóstico horizonte **H**.

## Implementación TSLib

| Componente | Ruta |
|----------|------|
| Proceso MLE | `tslib/core/sarima.py` — `SARIMAProcess` |
| API usuario | `tslib/models/sarima_model.py` — `SARIMAModel` |
| Selector de orden | `tslib/models/selection.py` — `SARIMAOrderSelector` |
| Workflow Spark | `tslib/spark/parallel_sarima_workflow.py` — `ParallelSARIMAWorkflow` |

## App Shiny

- **Lineal:** `SARIMAModel` (motor propio TSLib), alineado a `working_data_` y `order_` del workflow paralelo.
- **Paralelo:** `ParallelSARIMAWorkflow` (ventanas deslizantes × rejilla, pasos en naranja del diagrama).

## Periodo m

- Auto: `infer_seasonal_period()` desde frecuencia de fechas cuando hay columna temporal; si no, **m=12** por defecto.
- Manual: control **Periodo estacional (m)** en el paso de modelo.

## Cuándo usar SARIMA

Series con **patrón estacional estable** (mensual, semanal, etc.) además de tendencia o persistencia de corto plazo. Si no hay estacionalidad clara, preferir ARIMA.
