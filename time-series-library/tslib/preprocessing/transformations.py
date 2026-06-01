"""
Log transform for variance stabilization (Spark workflows and forecast scaling).
"""

from typing import Optional, Union

import numpy as np

from ..core.base import BaseTransformer


class LogTransformer(BaseTransformer):
    """
    Log transformation for variance stabilization.

    Applies natural logarithm: y' = log(y) or y' = log(y + c) if y has non-positive values.
    """

    def __init__(self, constant: Optional[float] = None):
        super().__init__()
        self.constant = constant
        self._fitted_constant = None

    def fit(self, data: Union[np.ndarray, list]) -> "LogTransformer":
        data = np.asarray(data, dtype=float)

        if np.any(data <= 0):
            if self.constant is None:
                self._fitted_constant = -np.min(data) + 1e-6
            else:
                self._fitted_constant = self.constant
        else:
            self._fitted_constant = 0.0

        self._fitted = True
        return self

    def transform(self, data: Union[np.ndarray, list]) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Transformer must be fitted before transform")

        data = np.asarray(data, dtype=float)
        return np.log(data + self._fitted_constant)

    def inverse_transform(self, data: Union[np.ndarray, list]) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Transformer must be fitted before inverse_transform")

        data = np.asarray(data, dtype=float)
        return np.exp(data) - self._fitted_constant
