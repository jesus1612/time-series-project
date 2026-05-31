"""Map forecasts from parallel workflow working_data space back to original scale."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..preprocessing.transformations import LogTransformer


def integrate_differences(
    forecasts: np.ndarray,
    base_series: np.ndarray,
    order: int,
) -> np.ndarray:
    """
    Integrate ``order`` differences back to the level of ``base_series``.

    ``forecasts`` are multi-step predictions of the highest-order differenced series.
    ``base_series`` is the undifferenced series in the same space used before diff
    (raw levels or log-transformed levels).
    """
    forecasts = np.asarray(forecasts, dtype=float).ravel()
    order = int(order)
    if order <= 0:
        return forecasts.copy()

    base = np.asarray(base_series, dtype=float).ravel()
    if base.size <= order:
        raise ValueError("base_series too short for differencing order")

    layers: list[np.ndarray] = [base.copy()]
    for _ in range(order):
        layers.append(np.diff(layers[-1]))

    out = np.zeros(len(forecasts), dtype=float)
    for i, f in enumerate(forecasts):
        layers[-1] = np.append(layers[-1], float(f))
        for k in range(order - 1, -1, -1):
            new_level = float(layers[k][-1] + layers[k + 1][-1])
            layers[k] = np.append(layers[k], new_level)
        out[i] = float(layers[0][-1])
    return out


def scale_working_forecast_to_original(
    forecasts: np.ndarray,
    *,
    data_: np.ndarray,
    differencing_order: int,
    log_transformer: Optional[LogTransformer] = None,
) -> np.ndarray:
    """Undo preprocessing (differencing, then log) applied before AR/MA/ARMA fit."""
    preds = np.asarray(forecasts, dtype=float).ravel()
    raw = np.asarray(data_, dtype=float).ravel()
    d = int(differencing_order or 0)

    if d > 0:
        if log_transformer is not None:
            base = np.asarray(log_transformer.transform(raw), dtype=float).ravel()
        else:
            base = raw.copy()
        preds = integrate_differences(preds, base, d)

    if log_transformer is not None:
        preds = np.asarray(log_transformer.inverse_transform(preds), dtype=float).ravel()

    return preds
