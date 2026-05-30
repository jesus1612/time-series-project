# Sampler — datasets for ARIMA benchmarks

CSV time series used to evaluate linear vs parallel ARIMA (app benchmark tab and scripts).

This folder lives in the unified repository [time-series-project](https://github.com/jesus1612/time-series-project); paths below are relative to that repo root (your clone directory may have another name).

## Layout

- `datasets/` — generated CSV files (run `generate_datasets.py`).
- `datasets/zagal_validation/` — 10 single-series slices from `zagal_csv.csv` (run `generate_zagal_validation_sets.py`).
- `generate_datasets.py` — builds or exports all series.
- `generate_zagal_validation_sets.py` — curated panel (lengths, pollutants, lat/lon) for ARIMA validation.
- `build_zagal_subseccion.py` — one-off slice (default CES + O3 → `zagal_subseccion.csv`; `--last-n` para recortes).
- `datasets/zagal_n300.csv`, `datasets/zagal_n400.csv` — CES O3, últimos 300 / 400 días.
- `ANALISIS_CRUCE.md` — template / notes for speedup vs *N* experiments (fill after runs).

## Files

| File | Description |
|------|-------------|
| `airline_passengers.csv` | Classic monthly airline passengers (statsmodels `AirPassengers` if available). |
| `sunspot_yearly.csv` | Annual sunspots (`sunspots` dataset). |
| `daily_temperatures.csv` | Synthetic smooth seasonal + noise (~3650 rows). |
| `sp500_daily.csv` | Synthetic log-random-walk style “finance” series (~2500 rows). |
| `synthetic_arima_211.csv` | Simulated ARIMA(2,1,1)-like integrated AR noise (known structure). |
| `large_synthetic_10k.csv` | Long stationary-ish series for timing. |
| `large_synthetic_50k.csv` | Same, 50k rows. |
| `arima_eval_benchmark.csv` | **Recommended for ARIMA quality checks**: ~960 daily points, no NaN; integrated ARMA(1,1) on differences (informal ARIMA(1,1,1)-style DGP with φ≈0.65, θ≈0.40, σ=1, level 100). Good for RMSE/MAPE on hold-out and comparing linear vs Spark workflow. |
| `sarima_eval_benchmark.csv` | **Recommended for SARIMA**: 240 monthly points (`date`, `sales`), clear seasonality with **m = 12**, slight trend + ARMA(1,1) noise; uniform `YYYY-MM-DD`, no NaN. Use periodo estacional 12 (o auto). |
| `validation_block_missing_nan.csv` | **QA — bloqueo faltantes**: 120 filas con 5 celdas vacías en `y` (tras cargar → NaN). |
| `validation_block_corrupt.csv` | **QA — bloqueo corruptos**: texto inválido (`N/A`, `ERROR_SENSOR`, …) e `inf` / `-inf` en `y`. |
| `validation_block_too_short.csv` | **QA — bloqueo serie corta**: 49 filas (< mínimo = 50). |

Regenerar los tres de bloqueo:

```bash
python3 sampler/generate_validation_block_datasets.py
```

## Usage

From the repository root:

```bash
python sampler/generate_datasets.py
```

Zagal validation panel (10 tests, no extra deps):

```bash
python3 sampler/generate_zagal_validation_sets.py
python3 sampler/generate_zagal_validation_sets.py --dry-run   # preview only
python3 sampler/generate_zagal_validation_sets.py --list-series
```

Requires: `numpy`, `pandas`; optional `statsmodels` for classic datasets.

## Large real-world sources (not in git)

Heavy public datasets for stress-testing the Spark workflow (download locally; do not commit multi‑GB files):

| Source | Script | Notes |
|--------|--------|--------|
| **NYC Yellow Taxi Trip Data** (TLC) | `scripts/download_nyc_yellow_taxi_sample.py` | Parquet from `d37ci6vzurychx.cloudfront.net/trip-data/`. Requires `pandas`, `pyarrow`. Produces `datasets/nyc_yellow_taxi_trip_sample.csv`. |
| **TfL Journey Data** (Transport for London) | `scripts/download_tfl_journey_sample.py` | Point `--path` to a CSV you downloaded from [TfL open data](https://data.tfl.gov.uk/). Produces `datasets/tfl_journey_sample.csv`. |

Add to `.gitignore` if you store large CSVs under `datasets/`:

```
nyc_yellow_taxi_trip_sample.csv
tfl_journey_sample.csv
```

## Policy

All sampler series are **complete** (no NaN), aligned with the app rule: missing values are not imputed.
