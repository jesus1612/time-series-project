"""Tests for shared ARIMA search bounds (auto_n)."""

from tslib.models.arima_grid_bounds import (
    arima_auto_n_bounds,
    arima_auto_n_config,
    resolve_arima_search_bounds,
)


def test_arima_auto_n_bounds_buckets():
    assert arima_auto_n_bounds(100) == (3, 3)
    assert arima_auto_n_bounds(499) == (3, 3)
    assert arima_auto_n_bounds(500) == (5, 5)
    assert arima_auto_n_bounds(5000) == (5, 5)


def test_resolve_from_workflow_config():
    class W:
        _d_max = 2
        _config = {"max_p": 2, "max_q": 4}
        results_ = {}

    b = resolve_arima_search_bounds(1000, workflow=W())
    assert b["max_p"] == 2
    assert b["max_q"] == 4
    assert b["max_d"] == 2
    assert b["source"] == "parallel_workflow_config"


def test_arima_auto_n_config_has_windows():
    cfg = arima_auto_n_config(600)
    assert cfg["max_p"] == 5
    assert cfg["num_sliding_windows"] == 5
    assert arima_auto_n_config(1074)["num_sliding_windows"] == 5
