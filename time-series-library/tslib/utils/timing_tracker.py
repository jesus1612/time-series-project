"""
Wall-clock timing for ARIMA pipelines — logs to logger ``tslib.arima.timing``.

Default: compact one-line summaries per route. Set ``TSLIB_VERBOSE_TIMING=1`` for every step.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Tuple

_TIMING_LOGGER = logging.getLogger("tslib.arima.timing")
_PREFIX = "[ARIMA-TIMING]"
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
        "tradicional_fit",
        "tradicional_forecast",
        "secuencial_fit",
        "paralelo_pipeline",
    }
)

_STEP_SHORT = {
    "step01_executor_warmup": "warmup",
    "step06_07_spark_sliding_fit": "sliding Spark",
    "step06_07_sequential_sliding_fit": "sliding seq",
    "step08b_full_sample_reconcile": "reconcile",
    "step10_backtest": "backtest",
    "step11_residual_diagnostics": "diagnóstico",
    "step13_final_mle_full_sample": "MLE final",
    "lineal_pmdarima_auto_arima_fit": "auto_arima",
}

_MIN_STEP_SECONDS = 0.08


def _emit(message: str) -> None:
    _TIMING_LOGGER.info("%s", message)
    if _VERBOSE:
        print(message, flush=True)


def _should_emit_step(route: str, key: str, seconds: float) -> bool:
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
    parts = [f"{_STEP_SHORT.get(k, k)} {v:.1f}s" for k, v in slow[:3]]
    if parts:
        return f"{_PREFIX} {route} · {total:.1f}s total ({', '.join(parts)})"
    return f"{_PREFIX} {route} · {total:.1f}s total"


class TimingTracker:
    """Accumulate step durations and emit a summary."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.steps: Dict[str, float] = {}
        self._t0: Optional[float] = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
        if _VERBOSE:
            _emit(f"{_PREFIX} {self.route} — inicio")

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
        _emit(f"{_PREFIX} {self.route} | {key}: {seconds:.4f}s{suffix}")

    def finish(self) -> Dict[str, float]:
        total = (time.perf_counter() - self._t0) if self._t0 is not None else 0.0
        self.steps["total_s"] = float(total)
        if _VERBOSE:
            _emit(f"{_PREFIX} {self.route} | TOTAL: {total:.4f}s")
            accounted = sum(v for k, v in self.steps.items() if k != "total_s")
            _emit(
                f"{_PREFIX} {self.route} | suma pasos etiquetados: {accounted:.4f}s "
                f"(Δ vs total: {total - accounted:+.4f}s)"
            )
        else:
            _emit(_compact_finish_line(self.route, total, self.steps))
        return dict(self.steps)

    def log_summary_block(self, title: str, timings: Dict[str, float]) -> None:
        if not _VERBOSE:
            return
        _emit(f"{_PREFIX} — {title}")
        for k in sorted(timings.keys()):
            if k == "total_s":
                continue
            _emit(f"{_PREFIX}   {k}: {timings[k]:.4f}s")
        if "total_s" in timings:
            _emit(f"{_PREFIX}   TOTAL: {timings['total_s']:.4f}s")
