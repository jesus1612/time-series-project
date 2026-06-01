"""Tests for parallel workflow forecast scaling back to original data scale."""

import numpy as np
import pytest

from tslib.preprocessing.transformations import LogTransformer
from tslib.spark.forecast_scaling import integrate_differences, scale_working_forecast_to_original


def test_integrate_differences_order_one():
    base = np.array([10.0, 12.0, 15.0])
    forecasts = np.array([1.5, 2.0])
    out = integrate_differences(forecasts, base, order=1)
    np.testing.assert_allclose(out, [16.5, 18.5], rtol=1e-9)


def test_integrate_differences_order_two():
    base = np.array([1.0, 4.0, 9.0, 16.0])
    forecasts = np.array([2.0])
    out = integrate_differences(forecasts, base, order=2)
    np.testing.assert_allclose(out, [25.0], rtol=1e-9)


def test_scale_working_forecast_log_and_diff():
    raw = np.array([10.0, 20.0, 40.0, 80.0])
    log_tf = LogTransformer()
    log_series = log_tf.transform(raw)
    diff_forecast = np.array([np.diff(log_series)[-1]])
    out = scale_working_forecast_to_original(
        diff_forecast,
        data_=raw,
        differencing_order=1,
        log_transformer=log_tf,
    )
    expected_level = raw[-1] * np.exp(diff_forecast[0])
    np.testing.assert_allclose(out, [expected_level], rtol=1e-9)


def test_scale_working_forecast_no_transform():
    raw = np.array([1.0, 2.0, 4.0, 7.0])
    diff_forecast = np.array([3.0, 1.0])
    out = scale_working_forecast_to_original(
        diff_forecast,
        data_=raw,
        differencing_order=1,
        log_transformer=None,
    )
    np.testing.assert_allclose(out, [10.0, 11.0], rtol=1e-9)
