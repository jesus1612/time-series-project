"""Tests for column suggestion helpers."""
import warnings

import pandas as pd

from tslib.preprocessing.column_suggestions import suggest_datetime_column, suggest_numeric_columns


def test_suggest_datetime_by_name():
    df = pd.DataFrame({"fecha": [1, 2], "y": [0.1, 0.2]})
    assert suggest_datetime_column(df) == "fecha"


def test_suggest_datetime_prefers_name_over_latitude():
    """Latitude must not win before an explicit fecha column (zagal-style layout)."""
    df = pd.DataFrame(
        {
            "station": ["ACO", "ACO"],
            "latitude": [19.63, 19.64],
            "Fecha": ["2008-01-01", "2008-01-02"],
        }
    )
    assert suggest_datetime_column(df) == "Fecha"


def test_suggest_datetime_iso_values_without_name():
    df = pd.DataFrame({"obs": ["2020-01-01", "2020-01-02"], "y": [1.0, 2.0]})
    assert suggest_datetime_column(df) == "obs"


def test_suggest_datetime_no_warnings_on_zagal_like_frame():
    df = pd.DataFrame(
        {
            "station": ["ACO"] * 3,
            "elemento": ["O3", "PM25", "SO2"],
            "latitude": [19.63, 19.63, 19.63],
            "fecha": ["2008-01-01"] * 3,
        }
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert suggest_datetime_column(df) == "fecha"
    assert not any("infer format" in str(w.message) for w in caught)


def test_suggest_numeric_mixed():
    df = pd.DataFrame({"a": [1, 2], "b": ["$1", "$2"]})
    cols = suggest_numeric_columns(df)
    assert "a" in cols and "b" in cols
