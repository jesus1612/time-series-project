"""Tests for SARIMA core and high-level model."""

import numpy as np
import pytest

from tslib.core.sarima import SARIMAProcess, apply_seasonal_differencing
from tslib.models.sarima_model import SARIMAModel


def _seasonal_series(n: int = 240, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    seasonal = 2.0 * np.sin(2 * np.pi * t / m)
    noise = rng.standard_normal(n) * 0.3
    return seasonal + noise + 0.01 * t


class TestSARIMAProcess:
    def test_seasonal_differencing_length(self):
        y = np.arange(50, dtype=float)
        d = apply_seasonal_differencing(y, period=12, D=1)
        assert len(d) == len(y) - 12

    def test_fit_and_predict(self):
        y = _seasonal_series()
        model = SARIMAProcess(
            ar_order=1,
            diff_order=0,
            ma_order=0,
            seasonal_ar_order=1,
            seasonal_diff_order=0,
            seasonal_ma_order=0,
            seasonal_period=12,
            n_jobs=1,
        )
        model.fit(y)
        fc = model.predict(steps=5)
        assert len(fc) == 5
        assert np.all(np.isfinite(fc))

    def test_residuals_finite(self):
        y = _seasonal_series()
        model = SARIMAProcess(1, 0, 0, 1, 0, 0, 12, n_jobs=1).fit(y)
        r = model.get_residuals()
        assert len(r) > 0
        assert np.all(np.isfinite(r))


class TestSARIMAModel:
    def test_auto_select_runs(self):
        y = _seasonal_series(n=180)
        m = SARIMAModel(auto_select=True, seasonal_period=12, validation=False, max_p=2, max_q=2, max_P=1, max_Q=1)
        m.fit(y)
        assert m.is_fitted
        assert len(m.order) == 7
        assert m.predict(steps=3).shape == (3,)
