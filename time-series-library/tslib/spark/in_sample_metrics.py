"""In-sample actual vs fitted on original data scale for parallel workflows."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ..preprocessing.transformations import LogTransformer


def _model_max_order(model: Any) -> int:
    ar = int(getattr(model, "ar_order", 0) or 0)
    ma = int(getattr(model, "ma_order", 0) or 0)
    if hasattr(model, "order") and not hasattr(model, "ar_order"):
        ar = int(getattr(model, "order", 0) or 0)
    return max(ar, ma)


def _reconstruct_working_from_top(
    top_val: float,
    layers: list[np.ndarray],
    int_d: int,
    t: int,
) -> float:
    """Integrate a top-layer value back to the working-series level at t + int_d."""
    cur = float(top_val)
    for k in range(int_d - 1, 0, -1):
        cur = float(layers[k][t + (int_d - 1 - k)] + cur)
    return float(layers[0][t + int_d - 1] + cur)


def _arima_integrated_in_sample(
    working: np.ndarray,
    fitted_d: np.ndarray,
    int_d: int,
    max_order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map ARIMAProcess in-sample fitted (levels on the differenced series) to working scale.

    Each fitted value is a one-step level on the differenced data, not a cumulative
    forecast increment — chaining must use actual working lags, not prior fitted levels.
    """
    working = np.asarray(working, dtype=float).ravel()
    fitted_d = np.asarray(fitted_d, dtype=float).ravel()
    n = len(fitted_d)
    if n == 0:
        return np.array([]), np.array([])

    if int_d <= 0:
        start = max_order
        return working[start : start + n], fitted_d

    layers: list[np.ndarray] = [working.copy()]
    for _ in range(int_d):
        layers.append(np.diff(layers[-1]))
    top = layers[-1]

    actual_w = np.zeros(n, dtype=float)
    fitted_w = np.zeros(n, dtype=float)
    for j in range(n):
        t_top = max_order + j
        actual_w[j] = _reconstruct_working_from_top(float(top[t_top]), layers, int_d, t_top)
        if int_d == 1:
            # one-step: predicted working[t+1] = working[t] + predicted diff[t]
            fitted_w[j] = float(working[t_top] + fitted_d[j])
        else:
            fitted_w[j] = _reconstruct_working_from_top(float(fitted_d[j]), layers, int_d, t_top)
    return actual_w, fitted_w


def _reconstruct_base_from_top(top_val: float, layers: list[np.ndarray], ext_d: int, t: int) -> float:
    cur = float(top_val)
    for k in range(ext_d - 1, 0, -1):
        cur = float(layers[k][t + (ext_d - 1 - k)] + cur)
    return float(layers[0][t + ext_d - 1] + cur)


def _external_diff_fitted_to_original(
    fitted_w: np.ndarray,
    data_: np.ndarray,
    ext_d: int,
    log_tf: Optional[LogTransformer],
    max_order: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate AR/MA/ARMA fitted values (on externally differenced series) to original scale."""
    fitted_w = np.asarray(fitted_w, dtype=float).ravel()
    if log_tf is not None:
        base = np.asarray(log_tf.transform(data_), dtype=float).ravel()
    else:
        base = np.asarray(data_, dtype=float).ravel()

    n = len(fitted_w)
    start = max_order
    if ext_d == 1:
        fitted_base = base[start : start + n] + fitted_w
        actual_base = base[start + 1 : start + 1 + n]
    else:
        layers = [base]
        for _ in range(ext_d):
            layers.append(np.diff(layers[-1]))
        top = layers[-1]
        actual_base = np.zeros(n, dtype=float)
        fitted_base = np.zeros(n, dtype=float)
        for j in range(n):
            t = start + j
            actual_base[j] = _reconstruct_base_from_top(float(top[t]), layers, ext_d, t)
            fitted_base[j] = _reconstruct_base_from_top(float(fitted_w[j]), layers, ext_d, t)

    if log_tf is not None:
        actual_out = np.asarray(log_tf.inverse_transform(actual_base), dtype=float).ravel()
        fitted_out = np.asarray(log_tf.inverse_transform(fitted_base), dtype=float).ravel()
    else:
        actual_out = actual_base
        fitted_out = fitted_base
    return actual_out, fitted_out


def parallel_workflow_in_sample_original(workflow: Any) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (actual, fitted) aligned on the original ``data_`` scale for error metrics.

    Uses the final fitted model in-sample predictions, undoing log / differencing
    preprocessing so metrics are comparable to the sequential reference route.
    """
    if workflow is None or not getattr(workflow, "fitted_", False):
        return np.array([]), np.array([])

    model = getattr(workflow, "_final_model", None)
    if model is None or not hasattr(model, "get_fitted_values"):
        return np.array([]), np.array([])

    actual = np.asarray(workflow.data_, dtype=float).ravel()
    log_tf = getattr(workflow, "_log_transformer", None)
    ext_d = int(getattr(workflow, "differencing_order_", 0) or 0)
    max_order = _model_max_order(model)

    if hasattr(model, "diff_order"):
        int_d = int(model.diff_order)
        working = np.asarray(model.original_data, dtype=float).ravel()
        fitted_d = np.asarray(model.get_fitted_values(), dtype=float).ravel()
        actual_w, fitted_w = _arima_integrated_in_sample(working, fitted_d, int_d, max_order)
        if log_tf is not None:
            idx = len(actual) - len(actual_w)
            actual_out = actual[idx : idx + len(actual_w)]
            fitted_out = np.asarray(log_tf.inverse_transform(fitted_w), dtype=float).ravel()
            return actual_out, fitted_out
        idx = len(actual) - len(actual_w)
        return actual[idx : idx + len(actual_w)], fitted_w

    working = np.asarray(workflow.working_data_, dtype=float).ravel()
    fitted_w = np.asarray(model.get_fitted_values(), dtype=float).ravel()
    start = max_order
    actual_w = working[start : start + len(fitted_w)]
    fitted_w = fitted_w[: len(actual_w)]

    if ext_d > 0:
        return _external_diff_fitted_to_original(fitted_w, actual, ext_d, log_tf, max_order)

    if log_tf is not None:
        idx = len(actual) - len(fitted_w)
        actual_out = actual[idx : idx + len(fitted_w)]
        fitted_out = np.asarray(log_tf.inverse_transform(fitted_w), dtype=float).ravel()
        return actual_out, fitted_out

    idx = len(actual) - len(fitted_w)
    return actual[idx : idx + len(fitted_w)], fitted_w
