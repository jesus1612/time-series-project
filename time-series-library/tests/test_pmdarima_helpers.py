"""Tests for pmdarima wrapper helpers."""

from unittest.mock import MagicMock

import numpy as np

from tslib.utils.pmdarima_helpers import (
    pmdarima_metric,
    pmdarima_order_tuple,
    pmdarima_residuals,
)


def test_pmdarima_order_tuple_from_attribute():
    model = MagicMock()
    model.order = (2, 1, 1)
    assert pmdarima_order_tuple(model) == (2, 1, 1)


def test_pmdarima_metric_method_and_value():
    m1 = MagicMock()
    m1.aic = 123.4
    assert pmdarima_metric(m1, "aic") == 123.4

    m2 = MagicMock()
    m2.bic = MagicMock(return_value=99.0)
    assert pmdarima_metric(m2, "bic") == 99.0


def test_pmdarima_residuals_from_method():
    model = MagicMock()
    model.resid = MagicMock(return_value=np.array([0.1, -0.2, 0.0]))
    out = pmdarima_residuals(model)
    np.testing.assert_allclose(out, [0.1, -0.2, 0.0])
