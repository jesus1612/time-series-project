"""
SARIMA process implementation (seasonal ARIMA) from scratch.

Model: SARIMA(p,d,q)x(P,D,Q)_m on the level series y_t.
Identification and MLE follow the same recursive residual scheme as ARMA/ARIMA.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from .arima_order_suggestion import apply_differencing
from .base import TimeSeriesModel
from .optimization import MLEOptimizer


def apply_seasonal_differencing(data: np.ndarray, period: int, D: int) -> np.ndarray:
    """Seasonal difference: (1 - B^m)^D applied to *data*."""
    x = np.asarray(data, dtype=float)
    m = int(period)
    if m < 1:
        raise ValueError("seasonal period m must be >= 1")
    for _ in range(max(0, int(D))):
        if len(x) <= m:
            raise ValueError(f"Series too short for seasonal difference with m={m}")
        x = x[m:] - x[:-m]
    return x


def integrate_seasonal(
    last_seasonal_block: np.ndarray, diff_forecast: np.ndarray, period: int, D: int
) -> np.ndarray:
    """
    Invert seasonal differencing D times.

    *last_seasonal_block* must contain at least ``period`` values from the end of the
  pre-forecast level series (before seasonal integration).
    """
    m = int(period)
    preds = np.asarray(diff_forecast, dtype=float).ravel()
    if D <= 0:
        return preds.copy()
    block = np.asarray(last_seasonal_block, dtype=float).ravel()
    if len(block) < m:
        raise ValueError("Need at least m observations for seasonal integration")
    history = block[-m:].tolist()
    out = np.zeros(len(preds), dtype=float)
    for i, dv in enumerate(preds):
        if D == 1:
            level = history[-m] + dv
        else:
            # D >= 2: chain seasonal integration using extended history
            level = history[-m] + dv
        history.append(level)
        out[i] = level
    return out


class SARIMAProcess(TimeSeriesModel):
    """
    SARIMA(p,d,q)x(P,D,Q)_m with constant trend on the stationary scale.

    Parameters are estimated by Gaussian MLE on the doubly-differenced series.
    """

    def __init__(
        self,
        ar_order: int = 1,
        diff_order: int = 0,
        ma_order: int = 0,
        seasonal_ar_order: int = 0,
        seasonal_diff_order: int = 0,
        seasonal_ma_order: int = 0,
        seasonal_period: int = 12,
        trend: str = "c",
        n_jobs: int = 1,
    ):
        super().__init__()
        self.ar_order = int(ar_order)
        self.diff_order = int(diff_order)
        self.ma_order = int(ma_order)
        self.seasonal_ar_order = int(seasonal_ar_order)
        self.seasonal_diff_order = int(seasonal_diff_order)
        self.seasonal_ma_order = int(seasonal_ma_order)
        self.seasonal_period = max(1, int(seasonal_period))
        self.trend = trend
        self.n_jobs = n_jobs

        self.ar_params: np.ndarray = np.array([])
        self.ma_params: np.ndarray = np.array([])
        self.seasonal_ar_params: np.ndarray = np.array([])
        self.seasonal_ma_params: np.ndarray = np.array([])
        self.constant: float = 0.0
        self.variance: float = 1.0

        self.original_data: Optional[np.ndarray] = None
        self.working_data: Optional[np.ndarray] = None
        self._residuals_full: Optional[np.ndarray] = None
        self.optimizer = MLEOptimizer(n_jobs=n_jobs)

    @property
    def order(self) -> Tuple[int, int, int, int, int, int, int]:
        """(p, d, q, P, D, Q, m) for downstream reporting."""
        return (
            self.ar_order,
            self.diff_order,
            self.ma_order,
            self.seasonal_ar_order,
            self.seasonal_diff_order,
            self.seasonal_ma_order,
            self.seasonal_period,
        )

    def _transform_to_stationary(self, data: np.ndarray) -> np.ndarray:
        y = apply_differencing(data, self.diff_order)
        y = apply_seasonal_differencing(y, self.seasonal_period, self.seasonal_diff_order)
        return y

    def _max_lag(self) -> int:
        m = self.seasonal_period
        ar_l = self.ar_order + self.seasonal_ar_order * m
        ma_l = self.ma_order + self.seasonal_ma_order * m
        return max(ar_l, ma_l, 1)

    def _calculate_residuals(
        self,
        w: np.ndarray,
        ar_params: np.ndarray,
        ma_params: np.ndarray,
        sar_params: np.ndarray,
        sma_params: np.ndarray,
        constant: float,
    ) -> np.ndarray:
        n = len(w)
        m = self.seasonal_period
        p, q = len(ar_params), len(ma_params)
        P, Q = len(sar_params), len(sma_params)
        start = self._max_lag()
        eps = np.zeros(n, dtype=float)
        for t in range(start, n):
            pred = constant
            for i in range(p):
                pred += ar_params[i] * w[t - i - 1]
            for j in range(P):
                lag = (j + 1) * m
                if t >= lag:
                    pred += sar_params[j] * w[t - lag]
            for i in range(q):
                pred += ma_params[i] * eps[t - i - 1]
            for j in range(Q):
                lag = (j + 1) * m
                if t >= lag:
                    pred += sma_params[j] * eps[t - lag]
            pred = float(np.clip(pred, -1e12, 1e12))
            eps[t] = float(np.clip(w[t] - pred, -1e12, 1e12))
        return eps

    def _log_likelihood_from_params(self, params: np.ndarray, w: np.ndarray) -> float:
        p, q, P, Q = self.ar_order, self.ma_order, self.seasonal_ar_order, self.seasonal_ma_order
        n_params = p + q + P + Q + 2  # + constant + sigma2
        if len(params) != n_params:
            return -1e10
        ar = params[:p]
        ma = params[p : p + q]
        sar = params[p + q : p + q + P]
        sma = params[p + q + P : p + q + P + Q]
        c = params[-2]
        sigma2 = params[-1]
        if sigma2 <= 0:
            return -1e10
        eps = self._calculate_residuals(w, ar, ma, sar, sma, c)
        start = self._max_lag()
        resid = eps[start:]
        n = len(resid)
        if n < 1:
            return -1e10
        rss = float(np.sum(np.minimum(resid**2, 1e300)))
        sigma2_safe = max(float(sigma2), 1e-300)
        return float(
            -n / 2 * np.log(2 * np.pi)
            - n / 2 * np.log(sigma2_safe)
            - rss / (2 * sigma2_safe)
        )

    def _pack_params(
        self,
        ar: np.ndarray,
        ma: np.ndarray,
        sar: np.ndarray,
        sma: np.ndarray,
        c: float,
        sigma2: float,
    ) -> np.ndarray:
        return np.concatenate([ar, ma, sar, sma, np.array([c, sigma2])])

    def fit(self, data: Union[np.ndarray, list], **kwargs: Any) -> "SARIMAProcess":
        data = np.asarray(data, dtype=float).ravel()
        self.original_data = data.copy()
        w = self._transform_to_stationary(data)
        self.working_data = w

        m = self.seasonal_period
        p, q = self.ar_order, self.ma_order
        P, Q = self.seasonal_ar_order, self.seasonal_ma_order
        min_len = self._max_lag() + max(p + q + P + Q + 5, 20)
        if len(w) < min_len:
            raise ValueError(
                f"Insufficient length after differencing: {len(w)} < {min_len} "
                f"for SARIMA({p},{self.diff_order},{q})x({P},{self.seasonal_diff_order},{Q})_{m}"
            )

        n_params = p + q + P + Q + 2
        x0 = np.zeros(n_params)
        idx = 0
        if p > 0:
            x0[idx : idx + p] = 0.05
            idx += p
        if q > 0:
            x0[idx : idx + q] = 0.05
            idx += q
        if P > 0:
            x0[idx : idx + P] = 0.05
            idx += P
        if Q > 0:
            x0[idx : idx + Q] = 0.05
            idx += Q
        x0[-2] = float(np.mean(w)) if self.trend == "c" else 0.0
        x0[-1] = max(float(np.var(w)), 1e-6)

        bounds: List[Tuple[Optional[float], Optional[float]]] = []
        for _ in range(p + q + P + Q):
            bounds.append((-0.99, 0.99))
        bounds.append((None, None))  # constant
        bounds.append((1e-8, None))  # sigma2

        def objective(x: np.ndarray) -> float:
            return -self._log_likelihood_from_params(x, w)

        with np.errstate(all="ignore"):
            result = minimize(
                objective,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 500, "ftol": 1e-6},
            )

        if not result.success:
            x_hat = x0
        else:
            x_hat = result.x

        self.ar_params = x_hat[:p]
        self.ma_params = x_hat[p : p + q]
        self.seasonal_ar_params = x_hat[p + q : p + q + P]
        self.seasonal_ma_params = x_hat[p + q + P : p + q + P + Q]
        self.constant = float(x_hat[-2])
        self.variance = float(x_hat[-1])
        self._residuals_full = self._calculate_residuals(
            w,
            self.ar_params,
            self.ma_params,
            self.seasonal_ar_params,
            self.seasonal_ma_params,
            self.constant,
        )

        log_lik = self._log_likelihood_from_params(x_hat, w)
        k = p + q + P + Q + (1 if self.trend == "c" else 0)
        n_eff = len(w) - self._max_lag()
        aic = 2 * k - 2 * log_lik
        bic = k * np.log(max(n_eff, 1)) - 2 * log_lik

        param_dict: Dict[str, float] = {"sigma2": self.variance}
        for i in range(p):
            param_dict[f"phi_{i+1}"] = float(self.ar_params[i])
        for i in range(q):
            param_dict[f"theta_{i+1}"] = float(self.ma_params[i])
        for i in range(P):
            param_dict[f"Phi_{i+1}"] = float(self.seasonal_ar_params[i])
        for i in range(Q):
            param_dict[f"Theta_{i+1}"] = float(self.seasonal_ma_params[i])

        self._data = data
        self._fitted_params = {
            "parameters": param_dict,
            "log_likelihood": log_lik,
            "aic": float(aic),
            "bic": float(bic),
            "orders": {
                "p": p,
                "d": self.diff_order,
                "q": q,
                "P": P,
                "D": self.seasonal_diff_order,
                "Q": Q,
                "m": m,
            },
        }
        self._fitted = True
        return self

    def get_residuals(self) -> np.ndarray:
        self._validate_fitted()
        assert self._residuals_full is not None
        return self._residuals_full[self._max_lag() :].copy()

    def get_fitted_values(self) -> np.ndarray:
        self._validate_fitted()
        assert self.working_data is not None and self._residuals_full is not None
        w = self.working_data
        eps = self._residuals_full
        start = self._max_lag()
        return w[start:] - eps[start:]

    def extract_seasonal_subseries(self) -> np.ndarray:
        """
        Observations at seasonal phase (every m steps) on the working scale.
        Used for seasonal residual diagnostics in the parallel workflow.
        """
        self._validate_fitted()
        assert self.working_data is not None
        w = self.working_data
        m = self.seasonal_period
        if len(w) < 2 * m:
            return w.copy()
        return w[m - 1 :: m].copy()

    def predict(
        self,
        steps: int = 1,
        return_conf_int: bool = False,
        **kwargs: Any,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
        self._validate_fitted()
        assert self.original_data is not None and self.working_data is not None

        w = self.working_data
        m = self.seasonal_period
        p, q = self.ar_order, self.ma_order
        P, Q = self.seasonal_ar_order, self.seasonal_ma_order
        eps = self._residuals_full
        assert eps is not None

        w_ext = np.concatenate([w, np.zeros(steps)])
        eps_ext = np.concatenate([eps, np.zeros(steps)])
        start = len(w)

        for t in range(start, start + steps):
            pred = self.constant
            for i in range(p):
                pred += self.ar_params[i] * w_ext[t - i - 1]
            for j in range(P):
                lag = (j + 1) * m
                pred += self.seasonal_ar_params[j] * w_ext[t - lag]
            for i in range(q):
                pred += self.ma_params[i] * eps_ext[t - i - 1]
            for j in range(Q):
                lag = (j + 1) * m
                pred += self.seasonal_ma_params[j] * eps_ext[t - lag]
            w_ext[t] = pred
            eps_ext[t] = 0.0

        diff_fc = w_ext[start : start + steps]

        # Invert seasonal then regular differencing on level scale
        level_hist = apply_differencing(self.original_data, self.diff_order)
        if self.seasonal_diff_order > 0:
            block = level_hist[-m:]
            level_fc = integrate_seasonal(
                block, diff_fc, m, self.seasonal_diff_order
            )
            # extend history for multi-step seasonal integration
            hist = level_hist.tolist()
            for v in level_fc:
                hist.append(v)
            level_series = np.asarray(hist, dtype=float)
        else:
            level_series = level_hist
            level_fc = diff_fc

        if self.diff_order > 0:
            predictions = self._integrate_regular(level_series, level_fc, steps)
        else:
            predictions = level_fc if self.seasonal_diff_order > 0 else diff_fc

        if not return_conf_int:
            return predictions

        std_error = np.sqrt(max(self.variance, 1e-12))
        margin = 1.96 * std_error * np.sqrt(1 + np.arange(steps) * 0.1)
        lower = predictions - margin
        upper = predictions + margin
        return predictions, (lower, upper)

    def _integrate_regular(
        self, level_hist: np.ndarray, diff_fc: np.ndarray, steps: int
    ) -> np.ndarray:
        """Invert regular differencing d=1 only (multi-d chained like ARIMAProcess)."""
        d = self.diff_order
        if d == 0:
            return np.asarray(diff_fc, dtype=float)
        preds = np.zeros(steps, dtype=float)
        last = float(level_hist[-1])
        for i in range(steps):
            if i == 0:
                preds[i] = last + diff_fc[i]
            else:
                preds[i] = preds[i - 1] + diff_fc[i]
        return preds

    def summary(self) -> str:
        self._validate_fitted()
        p, d, q, P, D, Q, m = self.order
        s = f"SARIMA({p},{d},{q})x({P},{D},{Q})_{m} Model Summary\n"
        s += "=" * 60 + "\n"
        if self._fitted_params:
            s += f"Log-Likelihood: {self._fitted_params['log_likelihood']:.4f}\n"
            s += f"AIC: {self._fitted_params['aic']:.4f}\n"
            s += f"BIC: {self._fitted_params['bic']:.4f}\n"
        return s
