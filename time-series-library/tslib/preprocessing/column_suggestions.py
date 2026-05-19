"""
Heuristics to suggest time-index and numeric value columns from a tabular frame.

TSLib does not read files; callers pass a pandas DataFrame after load. These
functions only inspect dtypes and names—no modeling.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

_DATETIME_KEYWORDS = (
    "date",
    "time",
    "timestamp",
    "fecha",
    "tiempo",
    "datetime",
)

# Fast probes for common uniform date strings (avoids dateutil fallback).
_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y")


def _column_name_suggests_datetime(col: str) -> bool:
    col_lower = str(col).lower()
    return any(kw in col_lower for kw in _DATETIME_KEYWORDS)


def _is_string_like(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _sample_parses_as_datetime(series: pd.Series, n: int = 10) -> bool:
    """True when the first non-null values look like a uniform date column."""
    if not _is_string_like(series):
        return False
    sample = series.dropna().head(n)
    if sample.empty:
        return False
    as_str = sample.astype(str).str.strip()
    for fmt in _DATE_FORMATS:
        parsed = pd.to_datetime(as_str, format=fmt, errors="coerce")
        if parsed.notna().all():
            return True
    return False


def suggest_datetime_column(df: pd.DataFrame) -> Optional[str]:
    """
    Suggest a column for time axis: name keywords, datetime dtype, or parseable values.

    Name/dtype matches take precedence over value parsing so numeric columns (e.g. latitude)
    are not mistaken for epochs. Value parsing only considers string-like columns and uses
    explicit formats (no slow dateutil fallback).

    Returns the first matching column name, or None.
    """
    for col in df.columns:
        if _column_name_suggests_datetime(str(col)):
            return str(col)
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)

    for col in df.columns:
        if _sample_parses_as_datetime(df[col]):
            return str(col)
    return None


def suggest_numeric_columns(df: pd.DataFrame) -> List[str]:
    """
    List columns usable as numeric series: native numeric dtypes plus object columns
    that convert after stripping common currency/percent formatting.
    """
    numeric_cols: List[str] = []
    numeric_cols.extend(df.select_dtypes(include=[np.number]).columns.tolist())

    object_like = df.select_dtypes(include=["object", "string"]).columns
    for col in object_like:
        if col in numeric_cols:
            continue
        try:
            sample = df[col].dropna().head(10)
            if len(sample) == 0:
                continue
            test_values = sample.astype(str).str.replace("$", "", regex=False)
            test_values = test_values.str.replace(",", "", regex=False)
            test_values = test_values.str.replace("%", "", regex=False)
            test_values = test_values.str.strip()
            pd.to_numeric(test_values, errors="raise")
            numeric_cols.append(str(col))
        except (ValueError, TypeError, AttributeError):
            continue

    return numeric_cols
