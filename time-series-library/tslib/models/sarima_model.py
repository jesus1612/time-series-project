"""
High-level SARIMA model interface.

SARIMA(p,d,q)x(P,D,Q)_m with automatic order selection and diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..core.base import TimeSeriesModel
from ..core.sarima import SARIMAProcess
from ..core.acf_pacf import ACFPACFAnalyzer
from ..core.stationarity import StationarityAnalyzer
from ..preprocessing.validation import DataValidator, DataQualityReport
from .selection import SARIMAOrderSelector


def infer_seasonal_period(
    dates: Optional[pd.Series] = None,
    default: int = 12,
) -> int:
    """
    Infer seasonal period *m* from datetime frequency when possible.

    Falls back to *default* (monthly seasonality) when frequency is unknown.
    """
    if dates is None or len(dates) < 3:
        return int(default)
    try:
        s = pd.to_datetime(dates, errors="coerce").dropna()
        if len(s) < 3:
            return int(default)
        inferred = pd.infer_freq(s)
        if inferred is None:
            return int(default)
        freq = inferred.upper()
        if freq.startswith("H"):
            return 24
        if freq in ("D", "B"):
            return 7
        if freq.startswith("W"):
            return 52
        if freq in ("M", "MS", "BM"):
            return 12
        if freq in ("Q", "QS", "BQ"):
            return 4
        if freq in ("A", "AS", "BA", "Y", "YS"):
            return 1
    except Exception:
        pass
    return int(default)


class SARIMAModel(TimeSeriesModel):
    """User-facing SARIMA with optional auto-selection of (p,d,q)x(P,D,Q,m)."""

    def __init__(
        self,
        order: Optional[Tuple[int, int, int, int, int, int, int]] = None,
        seasonal_period: Optional[int] = None,
        trend: str = "c",
        auto_select: bool = True,
        max_p: int = 3,
        max_d: int = 2,
        max_q: int = 3,
        max_P: int = 2,
        max_D: int = 1,
        max_Q: int = 2,
        validation: bool = True,
        n_jobs: int = 1,
    ):
        super().__init__()
        self.order = order
        self.seasonal_period = seasonal_period
        self.trend = trend
        self.auto_select = auto_select
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.max_P = max_P
        self.max_D = max_D
        self.max_Q = max_Q
        self.validation = validation
        self.n_jobs = n_jobs

        self._sarima_process: Optional[SARIMAProcess] = None
        self._data_validator = DataValidator() if validation else None
        self._order_selector = SARIMAOrderSelector(
            max_ar=max_p,
            max_ma=max_q,
            max_d=max_d,
            max_P=max_P,
            max_Q=max_Q,
            max_D=max_D,
            seasonal_period=seasonal_period or 12,
        )
        self._model_selection_results: Optional[Dict[str, Any]] = None

    def fit(self, data: Union[np.ndarray, pd.Series, list], **kwargs: Any) -> "SARIMAModel":
        if isinstance(data, pd.Series):
            data = data.values
        else:
            data = np.asarray(data, dtype=float)

        if self.validation and self._data_validator:
            validation_results = self._data_validator.validate(data)
            if not validation_results["is_valid"]:
                raise ValueError(f"Data validation failed: {validation_results['issues']}")
            quality_report = DataQualityReport(self._data_validator)
            self._data_quality_report = quality_report.generate_report(data)

        self._data = data
        m = self.seasonal_period
        if m is None:
            m = infer_seasonal_period(kwargs.get("dates"), default=12)
            self.seasonal_period = m
        self._order_selector.seasonal_period = m

        if self.auto_select or self.order is None:
            self.order = self._order_selector.select(data)
            self._model_selection_results = {
                "best_order": self.order,
                "selection_method": "SARIMAOrderSelector",
                "selector_results": self._order_selector.selection_results,
            }

        p, d, q, P, D, Q, m = self.order
        self._sarima_process = SARIMAProcess(
            ar_order=p,
            diff_order=d,
            ma_order=q,
            seasonal_ar_order=P,
            seasonal_diff_order=D,
            seasonal_ma_order=Q,
            seasonal_period=m,
            trend=self.trend,
            n_jobs=self.n_jobs,
        )
        self._sarima_process.fit(data, **kwargs)
        self._fitted_params = self._sarima_process._fitted_params
        self._fitted = True
        return self

    def predict(
        self,
        steps: int = 1,
        return_conf_int: bool = False,
        **kwargs: Any,
    ):
        self._validate_fitted()
        assert self._sarima_process is not None
        if return_conf_int:
            return self._sarima_process.predict(steps, return_conf_int=True, **kwargs)
        return self._sarima_process.predict(steps, return_conf_int=False, **kwargs)

    def get_residuals(self) -> np.ndarray:
        self._validate_fitted()
        assert self._sarima_process is not None
        return self._sarima_process.get_residuals()

    def get_fitted_values(self) -> np.ndarray:
        self._validate_fitted()
        assert self._sarima_process is not None
        return self._sarima_process.get_fitted_values()

    def summary(self) -> str:
        self._validate_fitted()
        assert self._sarima_process is not None
        return self._sarima_process.summary()
