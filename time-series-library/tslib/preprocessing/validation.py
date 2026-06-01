"""
Data validation utilities for time series preprocessing.

Policy matches the Shiny assistant: complete finite series only (no NaN, no inf),
minimum length.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from .constants import DEFAULT_MIN_SERIES_LENGTH


class DataValidator:
    """
    Validates univariate series before modeling.

    Invalid (blocks fit): length < min_length, any NaN, any non-finite value.
    """

    def __init__(self, min_length: int = DEFAULT_MIN_SERIES_LENGTH):
        self.min_length = int(min_length)
        self._validation_results: Optional[Dict[str, Any]] = None

    def validate(self, data: Union[np.ndarray, pd.Series, list]) -> Dict[str, Any]:
        data = np.asarray(data, dtype=float)

        results: Dict[str, Any] = {
            "is_valid": True,
            "issues": [],
            "warnings": [],
            "recommendations": [],
            "data_info": self._get_data_info(data),
        }

        if len(data) < self.min_length:
            results["is_valid"] = False
            results["issues"].append(
                f"Data too short: {len(data)} < {self.min_length}"
            )

        missing_info = self._check_missing_values(data)
        if missing_info["has_missing"]:
            results["is_valid"] = False
            results["issues"].append(
                "Missing values detected: "
                f"{missing_info['missing_count']} value(s) "
                "(complete finite series required)"
            )

        if np.any(np.isinf(data)):
            results["is_valid"] = False
            results["issues"].append("Infinite values detected")

        finite = data[np.isfinite(data)]
        if len(finite) == 0:
            results["is_valid"] = False
            if not any(str(i).startswith("Missing values") for i in results["issues"]):
                results["issues"].append("No finite numeric values in series")

        self._validation_results = results
        return results

    def _get_data_info(self, data: np.ndarray) -> Dict[str, Any]:
        finite = data[np.isfinite(data)]
        if len(finite) == 0:
            return {
                "length": len(data),
                "mean": float("nan"),
                "std": float("nan"),
                "min": float("nan"),
                "max": float("nan"),
                "median": float("nan"),
                "data_type": str(data.dtype),
            }
        return {
            "length": len(data),
            "mean": float(np.mean(finite)),
            "std": float(np.std(finite)),
            "min": float(np.min(finite)),
            "max": float(np.max(finite)),
            "median": float(np.median(finite)),
            "data_type": str(data.dtype),
        }

    def _check_missing_values(self, data: np.ndarray) -> Dict[str, Any]:
        missing_mask = np.isnan(data)
        missing_count = int(np.sum(missing_mask))
        missing_ratio = missing_count / len(data) if len(data) else 0.0
        return {
            "has_missing": missing_count > 0,
            "missing_count": missing_count,
            "missing_ratio": missing_ratio,
            "missing_indices": np.where(missing_mask)[0].tolist(),
        }

    @property
    def validation_results(self) -> Optional[Dict[str, Any]]:
        return self._validation_results


class DataQualityReport:
    """Text report wrapper around ``DataValidator.validate``."""

    def __init__(self, validator: DataValidator):
        self.validator = validator

    def generate_report(self, data: Union[np.ndarray, pd.Series, list]) -> str:
        results = self.validator.validate(data)
        info = results["data_info"]

        report = "Data Quality Report\n"
        report += "=" * 50 + "\n\n"
        report += "Data Information:\n"
        report += f"  Length: {info['length']}\n"
        report += f"  Mean: {info['mean']:.6f}\n"
        report += f"  Std: {info['std']:.6f}\n"
        report += f"  Min: {info['min']:.6f}\n"
        report += f"  Max: {info['max']:.6f}\n"
        report += f"  Median: {info['median']:.6f}\n\n"

        if results["issues"]:
            report += "Issues Found:\n"
            for issue in results["issues"]:
                report += f"  ❌ {issue}\n"
            report += "\n"

        status = "✅ VALID" if results["is_valid"] else "❌ INVALID"
        report += f"Overall Status: {status}\n"
        return report
