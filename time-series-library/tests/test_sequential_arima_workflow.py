"""Sequential ARIMA workflow (driver-only, no Spark session required)."""

import numpy as np
import pytest


def test_sequential_workflow_fit_smoke():
    from tslib.spark.parallel_arima_workflow import SequentialARIMAWorkflow

    rng = np.random.default_rng(42)
    n = 180
    eps = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + eps[t]

    wf = SequentialARIMAWorkflow(verbose=False, grid_mode="auto_n", d_max=2)
    assert wf._execution_mode == "sequential"
    assert wf.spark is None
    wf.fit(y)
    assert wf.fitted_
    assert wf.order_ is not None
    assert wf.results_["step4_5_sliding_fitting"].get("execution") == "sequential"
    pred = wf.predict(steps=2, return_conf_int=False)
    assert len(pred) == 2


def test_sequential_subclass_default_mode():
    from tslib.spark.parallel_arima_workflow import SequentialARIMAWorkflow

    wf = SequentialARIMAWorkflow(verbose=False)
    assert wf._execution_mode == "sequential"
