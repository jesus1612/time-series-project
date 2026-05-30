"""
ARIMA evaluation helpers: linear reference (pmdarima auto_arima) and legacy statsmodels.

Used for benchmarking / validation against TSLib parallel ARIMA.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..metrics.evaluation import ForecastMetrics
from ..models.arima_grid_bounds import resolve_arima_search_bounds


def _pmdarima_order_tuple(model: Any) -> Tuple[int, int, int]:
    """pmdarima exposes ``order`` as a tuple, not ``order()``."""
    o = getattr(model, "order", None)
    if callable(o):
        o = o()
    if o is None:
        raise ValueError("pmdarima model has no order")
    return tuple(int(x) for x in o)


def _pmdarima_metric(model: Any, name: str) -> Optional[float]:
    """Read AIC/BIC whether pmdarima exposes a value or a method."""
    val = getattr(model, name, None)
    if val is None:
        return None
    if callable(val):
        val = val()
    return float(val)


def _pmdarima_residuals(model: Any) -> np.ndarray:
    """pmdarima fitted models expose ``resid()`` as a method, not an array attribute."""
    res = getattr(model, "resid", None)
    if callable(res):
        res = res()
    if res is None:
        return np.zeros(0, dtype=float)
    return np.asarray(res, dtype=float).ravel()


def statsmodels_arima_forecast(
    train: np.ndarray,
    order: Tuple[int, int, int],
    horizon: int,
) -> np.ndarray:
    """
    One-step reference: fit statsmodels ARIMA on train and forecast ``horizon`` steps.

    Parameters
    ----------
    train : array
        Training series (1-D, no NaN).
    order : (p, d, q)
        Fixed ARIMA order.
    horizon : int
        Number of out-of-sample steps.

    Returns
    -------
    ndarray
        Forecast vector of length ``horizon`` (or shorter if model fails partially).
    """
    from statsmodels.tsa.arima.model import ARIMA

    y = np.asarray(train, dtype=float).ravel()
    p, d, q = order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = ARIMA(y, order=(p, d, q)).fit()
        fc = res.forecast(horizon)
    out = np.asarray(fc, dtype=float).ravel()
    return out


def statsmodels_arima_fit_only(train: np.ndarray, order: Tuple[int, int, int]) -> None:
    """Fit statsmodels ARIMA on full array (for timing parity with TSLib ``.fit``)."""
    from statsmodels.tsa.arima.model import ARIMA

    y = np.asarray(train, dtype=float).ravel()
    p, d, q = order
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ARIMA(y, order=(p, d, q)).fit()


def pmdarima_auto_arima_fit_and_forecast(
    train: np.ndarray,
    horizon: int,
    *,
    n_obs: Optional[int] = None,
    workflow: Optional[Any] = None,
    max_d: int = 2,
) -> Tuple[np.ndarray, Tuple[int, int, int], Dict[str, int]]:
    """
    Fit ``pmdarima.auto_arima`` (R ``forecast::auto.arima`` analogue) and forecast.

    Search bounds match TSLib auto_n / parallel workflow config when ``workflow`` is set.
    """
    from pmdarima import auto_arima

    y = np.asarray(train, dtype=float).ravel()
    n = int(n_obs if n_obs is not None else len(y))
    bounds = resolve_arima_search_bounds(n, workflow=workflow, max_d_default=max_d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = auto_arima(
            y,
            start_p=0,
            start_q=0,
            max_p=int(bounds["max_p"]),
            max_q=int(bounds["max_q"]),
            max_d=int(bounds["max_d"]),
            seasonal=False,
            stepwise=True,
            information_criterion="aicc",
            suppress_warnings=True,
            error_action="ignore",
            trace=False,
        )
    order = _pmdarima_order_tuple(model)
    fc = np.asarray(model.predict(n_periods=int(horizon)), dtype=float).ravel()
    return fc, order, bounds


def pmdarima_auto_arima_fit_only(
    train: np.ndarray,
    *,
    n_obs: Optional[int] = None,
    workflow: Optional[Any] = None,
    max_d: int = 2,
) -> None:
    """Timing helper: full auto_arima search + fit on ``train``."""
    pmdarima_auto_arima_fit_and_forecast(
        train, horizon=1, n_obs=n_obs, workflow=workflow, max_d=max_d
    )


def holdout_error_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> Dict[str, float]:
    """RMSE, MAE, MAPE for aligned actual vs predicted."""
    a = np.asarray(actual, dtype=float).ravel()
    p = np.asarray(predicted, dtype=float).ravel()
    m = min(len(a), len(p))
    if m == 0:
        return {"rmse": float("nan"), "mae": float("nan"), "mape": float("nan")}
    a, p = a[:m], p[:m]
    return {
        "rmse": float(ForecastMetrics.rmse(a, p)),
        "mae": float(ForecastMetrics.mae(a, p)),
        "mape": float(ForecastMetrics.mape(a, p)),
    }
