"""
Numeric coercion for tabular value columns (currency / percent strings).

Shared by the Shiny app, chunked CSV ingestion, and column suggestion helpers.
"""

from __future__ import annotations

import pandas as pd


def coerce_series_to_numeric(series: pd.Series) -> pd.Series:
    """
    Parse a value column to float64.

    Strips common ``$``, ``,``, and ``%`` decorations then uses ``pd.to_numeric``
    with ``errors='coerce'`` (unparseable cells become NaN).
    """
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = series.astype(str)
    cleaned = cleaned.str.replace("$", "", regex=False)
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace("%", "", regex=False)
    cleaned = cleaned.str.strip()
    return pd.to_numeric(cleaned, errors="coerce")
