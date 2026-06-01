"""Helpers for pmdarima fitted models (order, metrics, residuals)."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np


def pmdarima_order_tuple(model: Any) -> Tuple[int, int, int]:
    """pmdarima exposes ``order`` as a tuple, not ``order()``."""
    o = getattr(model, "order", None)
    if callable(o):
        o = o()
    if o is None:
        raise ValueError("pmdarima model has no order")
    return tuple(int(x) for x in o)


def pmdarima_metric(model: Any, name: str) -> Optional[float]:
    """Read AIC/BIC whether pmdarima exposes a value or a method."""
    val = getattr(model, name, None)
    if val is None:
        return None
    if callable(val):
        val = val()
    return float(val)


def pmdarima_residuals(model: Any) -> np.ndarray:
    """pmdarima fitted models expose ``resid()`` as a method, not an array attribute."""
    res = getattr(model, "resid", None)
    if callable(res):
        res = res()
    if res is None:
        return np.zeros(0, dtype=float)
    return np.asarray(res, dtype=float).ravel()
