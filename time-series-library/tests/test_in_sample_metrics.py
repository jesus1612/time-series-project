"""In-sample error metrics for parallel workflows on original scale."""

import numpy as np

from tslib.metrics.evaluation import ForecastMetrics
from tslib.spark.in_sample_metrics import parallel_workflow_in_sample_original


def test_arima_in_sample_mape_reasonable_vs_mae():
    """In-sample MAPE must track MAE; bad integration inflates MAPE while forecasts stay OK."""
    from tslib.spark.parallel_arima_workflow import SequentialARIMAWorkflow

    rng = np.random.default_rng(7)
    n = 200
    eps = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.65 * y[t - 1] + eps[t] + 30.0

    wf = SequentialARIMAWorkflow(verbose=False, grid_mode="auto_n", d_max=2)
    wf.fit(y)
    actual, fitted = parallel_workflow_in_sample_original(wf)
    mae = float(np.mean(np.abs(actual - fitted)))
    mape = ForecastMetrics.mape(actual, fitted)
    denom = max(float(np.mean(np.abs(actual))), 1e-12)
    implied_mape = 100.0 * mae / denom
    assert mape < implied_mape * 3.0 + 5.0


def test_arima_in_sample_tracks_multi_step_forecast_quality():
    """Similar in-sample fit and short-horizon forecast should yield comparable error scale."""
    from tslib.spark.parallel_arima_workflow import SequentialARIMAWorkflow

    rng = np.random.default_rng(21)
    y = 20.0 + np.cumsum(rng.normal(0, 1.2, size=180))

    wf = SequentialARIMAWorkflow(verbose=False, grid_mode="auto_n", d_max=2)
    wf.fit(y)
    actual, fitted = parallel_workflow_in_sample_original(wf)
    in_mae = float(np.mean(np.abs(actual - fitted)))

    fc = np.asarray(wf.predict(steps=10), dtype=float).ravel()
    naive_mae = float(np.mean(np.abs(fc - y[-1])))
    assert in_mae < np.std(y) * 2.0
    assert naive_mae < np.std(y) * 3.0


def test_external_diff_ar_in_sample_on_original_scale():
    from tslib.spark.parallel_ar_workflow import SequentialARWorkflow

    rng = np.random.default_rng(11)
    y = 25.0 + np.cumsum(rng.normal(0.5, 1.5, size=160))

    wf = SequentialARWorkflow(verbose=False, grid_mode="auto_n", d_max=2)
    wf.fit(y)
    actual, fitted = parallel_workflow_in_sample_original(wf)
    assert actual.size > 0
    assert np.mean(np.abs(actual - fitted)) < np.std(y)
