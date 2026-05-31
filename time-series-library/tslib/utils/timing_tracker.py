"""
Wall-clock timing for ARIMA pipelines — logs every step to terminal and logger.

Use logger name ``tslib.arima.timing`` (INFO). Also prints when handlers are absent.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

_TIMING_LOGGER = logging.getLogger("tslib.arima.timing")
_PREFIX = "[ARIMA-TIMING]"
_VERBOSE = os.environ.get("TSLIB_VERBOSE_TIMING", "").strip() in ("1", "true", "yes")


def _emit(message: str) -> None:
    _TIMING_LOGGER.info("%s", message)
    if _VERBOSE:
        print(message, flush=True)


class TimingTracker:
    """Accumulate step durations and emit a summary."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.steps: Dict[str, float] = {}
        self._t0: Optional[float] = None

    def start(self) -> None:
        self._t0 = time.perf_counter()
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
        suffix = f" ({detail})" if detail else ""
        _emit(f"{_PREFIX} {self.route} | {key}: {seconds:.4f}s{suffix}")

    def finish(self) -> Dict[str, float]:
        total = (time.perf_counter() - self._t0) if self._t0 is not None else 0.0
        self.steps["total_s"] = float(total)
        _emit(f"{_PREFIX} {self.route} | TOTAL: {total:.4f}s")
        accounted = sum(v for k, v in self.steps.items() if k != "total_s")
        _emit(
            f"{_PREFIX} {self.route} | suma pasos etiquetados: {accounted:.4f}s "
            f"(Δ vs total: {total - accounted:+.4f}s)"
        )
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
