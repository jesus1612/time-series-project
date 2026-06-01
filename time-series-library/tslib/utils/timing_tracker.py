"""
Wall-clock timing for model pipelines — logs to logger ``tslib.timing``.

Default: compact one-line summaries per route. Set ``TSLIB_VERBOSE_TIMING=1`` for every step.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Tuple

_TIMING_LOGGER = logging.getLogger("tslib.timing")
_PREFIX = "[TIMING]"
_VERBOSE = os.environ.get("TSLIB_VERBOSE_TIMING", "").strip().lower() in ("1", "true", "yes")

# Routes that only emit a single total line in compact mode (no per-step noise).
_COMPACT_FINISH_ONLY_ROUTES = frozenset(
    {
        "arima_completo_app",
        "paralelo_pipeline",
        "secuencial_pipeline",
        "paralelo_forecast",
    }
)

# No log lines (steps still recorded in ``finish()`` return value).
_SILENT_ROUTES = frozenset(
    {
        "arima_completo_app",
        "paralelo_workflow_detalle",
        "secuencial_workflow_detalle",
        "paralelo_forecast",
        "lineal_auto_arima",
    }
)

# Workflow steps worth showing individually in compact mode.
_KEY_STEPS = frozenset(
    {
        "step01_executor_warmup",
        "step06_07_spark_sliding_fit",
        "step06_07_sequential_sliding_fit",
        "step08_global_selection_aicc",
        "step08b_full_sample_reconcile",
        "step10_backtest",
        "step11_residual_diagnostics",
        "step13_final_mle_full_sample",
        "lineal_pmdarima_auto_arima_fit",
        "paralelo_workflow_fit",
        "paralelo_workflow_forecast",
        "secuencial_workflow_fit",
        "secuencial_workflow_forecast",
        "secuencial_fit",
        "secuencial_forecast",
        "paralelo_pipeline",
    }
)

_ROUTE_LABEL = {
    "arima_completo_app": "app",
    "paralelo_pipeline": "paralelo",
    "paralelo_workflow": "paralelo",
    "paralelo_workflow_detalle": "paralelo",
    "paralelo_forecast": "paralelo",
    "secuencial_pipeline": "secuencial",
    "secuencial_workflow": "secuencial",
    "secuencial_workflow_detalle": "secuencial",
    "lineal_auto_arima": "secuencial",
}

_STEP_LABEL = {
    "step01_executor_warmup": "warmup",
    "step06_07_spark_sliding_fit": "sliding Spark",
    "step06_07_sequential_sliding_fit": "sliding seq",
    "step08_global_selection_aicc": "selección",
    "step08b_full_sample_reconcile": "reconcile",
    "step10_backtest": "backtest",
    "step11_residual_diagnostics": "diagnóstico",
    "step13_final_mle_full_sample": "MLE final",
    "lineal_pmdarima_auto_arima_fit": "ajuste",
    "paralelo_workflow_fit": "ajuste",
    "paralelo_workflow_forecast": "pronóstico",
    "secuencial_workflow_fit": "ajuste",
    "secuencial_workflow_forecast": "pronóstico",
    "secuencial_fit": "ajuste",
    "secuencial_forecast": "pronóstico",
    "paralelo_pipeline": "pipeline",
}

_MIN_STEP_SECONDS = 0.08


def _route_label(route: str) -> str:
    return _ROUTE_LABEL.get(route, route.replace("_", " "))


def _step_label(key: str) -> str:
    return _STEP_LABEL.get(key, key.replace("_", " "))


def _emit(message: str) -> None:
    _TIMING_LOGGER.info("%s", message)
    if _VERBOSE:
        print(message, flush=True)


def _should_emit_step(route: str, key: str, seconds: float) -> bool:
    if route in _SILENT_ROUTES:
        return False
    if _VERBOSE:
        return True
    if route in _COMPACT_FINISH_ONLY_ROUTES:
        return False
    if key in _KEY_STEPS and seconds >= _MIN_STEP_SECONDS:
        return True
    return seconds >= 0.25


def _compact_finish_line(route: str, total: float, steps: Dict[str, float]) -> str:
    slow: list[Tuple[str, float]] = [
        (k, v)
        for k, v in steps.items()
        if k != "total_s" and v >= _MIN_STEP_SECONDS
    ]
    slow.sort(key=lambda x: -x[1])
    parts = [f"{_step_label(k)} {v:.1f}s" for k, v in slow[:3]]
    label = _route_label(route)
    if parts:
        return f"{_PREFIX} {label} · {total:.1f}s total ({', '.join(parts)})"
    return f"{_PREFIX} {label} · {total:.1f}s total"


class TimingTracker:
    """Accumulate step durations and emit a summary."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.steps: Dict[str, float] = {}
        self._t0: Optional[float] = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        if _VERBOSE and self.route not in _SILENT_ROUTES:
            _emit(f"{_PREFIX} {_route_label(self.route)} — inicio")

    @contextmanager
    def step(self, key: str, detail: str = "") -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            self.record(key, elapsed, detail)

    def record(self, key: str, seconds: float, detail: str = "") -> None:
        self.steps[key] = float(seconds)
        if not _should_emit_step(self.route, key, float(seconds)):
            return
        suffix = f" ({detail})" if detail else ""
        _emit(
            f"{_PREFIX} {_route_label(self.route)} | {_step_label(key)}: {seconds:.4f}s{suffix}"
        )

    def finish(self) -> Dict[str, float]:
        total = (time.perf_counter() - self._t0) if self._t0 is not None else 0.0
        self.steps["total_s"] = float(total)
        if self.route not in _SILENT_ROUTES:
            if _VERBOSE:
                _emit(f"{_PREFIX} {_route_label(self.route)} | TOTAL: {total:.4f}s")
                accounted = sum(v for k, v in self.steps.items() if k != "total_s")
                _emit(
                    f"{_PREFIX} {_route_label(self.route)} | suma pasos: {accounted:.4f}s "
                    f"(Δ vs total: {total - accounted:+.4f}s)"
                )
            else:
                _emit(_compact_finish_line(self.route, total, self.steps))
        return dict(self.steps)

    def log_summary_block(self, title: str, timings: Dict[str, float]) -> None:
        if not _VERBOSE or self.route in _SILENT_ROUTES:
            return
        _emit(f"{_PREFIX} — {title}")
        for k in sorted(timings.keys()):
            if k == "total_s":
                continue
            _emit(f"{_PREFIX}   {_step_label(k)}: {timings[k]:.4f}s")
        if "total_s" in timings:
            _emit(f"{_PREFIX}   TOTAL: {timings['total_s']:.4f}s")
