"""
Regression tests for ParallelSARIMAWorkflow (requires PySpark + Java).

Skip entirely when Spark is not available.
"""

import numpy as np
import pytest

from tslib.utils.checks import check_spark_availability

pytestmark = pytest.mark.skipif(
    not check_spark_availability(),
    reason="PySpark / Java not available",
)


def _seasonal_ar_series(n: int = 240, m: int = 12, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n) * 0.4
    y = np.zeros(n)
    for t in range(m, n):
        y[t] = 0.5 * y[t - m] + 0.3 * y[t - 1] + eps[t]
    return y


def test_workflow_fit_smoke_and_results_keys():
    from tslib.spark import ParallelSARIMAWorkflow

    y = _seasonal_ar_series()
    wf = ParallelSARIMAWorkflow(
        verbose=False,
        grid_mode="auto_n",
        d_max=1,
        D_max=1,
        seasonal_period=12,
    )
    wf.fit(y)
    assert wf.fitted_
    assert wf.order_ is not None
    assert len(wf.order_) == 7
    res = wf.get_results()
    assert "order" in res
    assert "config" in res
    assert res["config"].get("seasonal_period") == 12
    assert "step1_differencing" in res["step_results"]
