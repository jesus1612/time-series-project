"""Simple execution log helpers for the Shiny wizard."""
from __future__ import annotations

import asyncio
import logging
import re
import sys
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Set

from shiny import reactive

_ENGINE_LOGGER_NAMES = ("tslib.spark", "tslib.timing")

_JVM_STDERR_NOISE = (
    "Using incubator modules",
    "log4j",
    "loopback address",
    "SPARK_LOCAL_IP",
    "NativeCodeLoader",
    "Setting default log level",
    "To adjust logging level",
    "Using Spark's default log4j",
)

_SKIP_TIMING_ROUTES = frozenset({"app"})

_ROUTE_LABELS = {
    "paralelo": "Paralelo",
    "secuencial": "Secuencial",
    "app": "Análisis",
    "paralelo_workflow": "Paralelo",
    "secuencial_workflow": "Secuencial",
    "paralelo_pipeline": "Paralelo",
    "secuencial_pipeline": "Secuencial",
}

_STEP_LABELS = {
    "warmup": "Calentamiento",
    "ajuste": "Ajuste",
    "pronóstico": "Pronóstico",
    "pipeline": "Pipeline",
    "selección": "Selección de orden",
    "backtest": "Backtest",
    "diagnóstico": "Diagnóstico residuos",
    "MLE final": "Ajuste final MLE",
    "sliding Spark": "Ventanas Spark",
    "sliding seq": "Ventanas secuenciales",
    "reconcile": "Reconciliación",
    "step01_executor_warmup": "Calentamiento Spark",
    "step02_differencing_adf_kpss": "Estacionariedad",
    "step03_working_series": "Serie de trabajo",
    "step04_grid_pq_acf_pacf": "Rejilla p/q",
    "step05_sliding_windows": "Ventanas deslizantes",
    "step09_fixed_windows": "Ventanas fijas",
    "step10_backtest": "Backtest",
    "step11_residual_diagnostics": "Diagnóstico residuos",
    "step13_final_mle_full_sample": "Ajuste final MLE",
    "step14_predict": "Pronóstico",
    "paralelo_workflow_fit": "Ajuste",
    "paralelo_workflow_forecast": "Pronóstico",
    "secuencial_workflow_fit": "Ajuste workflow TSLib",
    "secuencial_workflow_forecast": "Pronóstico workflow TSLib",
    "secuencial_fit": "Ajuste secuencial",
    "secuencial_forecast": "Pronóstico secuencial",
    "paralelo_pipeline": "Pipeline",
}


async def flush_ui(*, delay_s: float = 0.05) -> None:
    """Yield so the client can render incremental log updates."""
    await asyncio.sleep(delay_s)


def short_error(label: str, exc: BaseException, *, max_len: int = 100) -> str:
    msg = str(exc).replace("\n", " ").strip()
    if len(msg) > max_len:
        msg = msg[: max_len - 1] + "…"
    return f"⚠ {label}: {msg}"


def reset_exec_log(app_state: reactive.Value) -> None:
    st = app_state.get().copy()
    st["execution_log"] = []
    st["runtime_warnings"] = []
    app_state.set(st)


def _append_exec_log_sync(app_state: reactive.Value, message: str) -> None:
    st = app_state.get().copy()
    logs = list(st.get("execution_log") or [])
    logs.append(message)
    st["execution_log"] = logs
    app_state.set(st)


async def push_exec_log(
    app_state: reactive.Value,
    message: str,
    *,
    flush: bool = True,
    delay_s: float = 0.05,
) -> None:
    _append_exec_log_sync(app_state, message)
    if flush:
        await flush_ui(delay_s=delay_s)


def order_label(model_type: str, order: Any) -> str:
    if order is None:
        return ""
    if model_type == "SARIMA" and isinstance(order, (tuple, list)) and len(order) == 7:
        p, d, q, P, D, Q, m = order
        return f"SARIMA({p},{d},{q})×({P},{D},{Q})[{m}]"
    if isinstance(order, (tuple, list)):
        inner = ",".join(str(int(x)) for x in order)
        return f"{model_type}({inner})"
    return f"{model_type}{order}"


def _strip_logger_prefix(msg: str) -> str:
    """Drop root/basicConfig timestamp prefix when present."""
    if " - tslib." in msg and " - INFO - " in msg:
        parts = msg.split(" - ", 3)
        if len(parts) >= 4:
            return parts[3].strip()
    return msg.strip()


def _is_jvm_noise(text: str) -> bool:
    return any(fragment in text for fragment in _JVM_STDERR_NOISE)


def _format_spark_init(body: str) -> Optional[str]:
    if body.startswith("Spark ·") or body.startswith("Rejilla ·"):
        return body
    if body.startswith("source="):
        if "session_reused=True" in body:
            return None
        return "Spark · sesión iniciada"
    if "app=" in body and "master=" in body:
        master = re.search(r"master=(\S+)", body)
        return f"Spark · {master.group(1) if master else 'local'}"
    if "defaultParallelism=" in body:
        n = re.search(r"defaultParallelism=(\d+)", body)
        return f"Spark · {n.group(1) if n else '?'} particiones" if n else None
    if "modo local:" in body:
        slots = re.search(r"~(\d+) slot", body)
        return f"Spark · {slots.group(1) if slots else '?'} hilos locales" if slots else None
    if body.startswith("nota:") or "workers remotos" in body:
        return None
    if "memoria driver=" in body:
        mem = re.search(r"driver=(\S+)\s+executor=(\S+)", body)
        if mem:
            return f"Spark · memoria {mem.group(1)}/{mem.group(2)}"
        return None
    if body.startswith("ventanas |"):
        return _format_spark_windows(body[len("ventanas | ") :])
    return None


def _format_spark_windows(body: str) -> Optional[str]:
    if body.startswith("n_obs="):
        n_obs = re.search(r"n_obs=(\d+)", body)
        d = re.search(r"\bd=(\d+)", body)
        parts = [f"{n_obs.group(1)} obs" if n_obs else "serie"]
        if d:
            parts.append(f"d={d.group(1)}")
        return f"Rejilla · {' · '.join(parts)}"
    if "combinaciones (p,d,q)=" in body:
        n = re.search(r"combinaciones \(p,d,q\)=(\d+)", body)
        fits = re.search(r"ajustes paso 5-7 ≈ (\d+)", body)
        if n and fits:
            return f"Rejilla · {n.group(1)} órdenes · ~{fits.group(1)} ajustes"
        return None
    if "orden preliminar" in body:
        order = re.search(r"ARIMA\(([^)]+)\)", body)
        if order:
            return f"Orden preliminar · ARIMA({order.group(1)})"
        return None
    if "deslizantes:" in body or "fijas" in body or "particiones Spark" in body:
        return None
    if "ejecución secuencial" in body:
        return None
    return None


def _format_timing(body: str) -> Optional[str]:
    if "— inicio" in body or "suma pasos etiquetados" in body:
        return None
    if body.startswith("—") or body.startswith("  "):
        return None

    compact = re.match(r"(\S+) · ([0-9.]+)s total(?: \((.+)\))?", body)
    if compact:
        route, seconds, _detail = compact.groups()
        if route in _SKIP_TIMING_ROUTES:
            return None
        label = _ROUTE_LABELS.get(route, route.replace("_", " "))
        return f"{label} · {float(seconds):.1f}s total"

    total_match = re.match(r"(\S+) \| TOTAL: ([0-9.]+)s", body)
    if total_match:
        route, seconds = total_match.groups()
        if route in _SKIP_TIMING_ROUTES:
            return None
        label = _ROUTE_LABELS.get(route, route)
        return f"{label} · {float(seconds):.1f}s total"

    step_match = re.match(r"(\S+) \| (\S+): ([0-9.]+)s(?: \(.+\))?", body)
    if step_match:
        route, step, seconds = step_match.groups()
        if route in _SKIP_TIMING_ROUTES:
            return None
        elapsed = float(seconds)
        if elapsed < 0.05 and step not in ("step10_backtest", "step13_final_mle_full_sample"):
            return None
        route_label = _ROUTE_LABELS.get(route, route)
        step_label = _STEP_LABELS.get(step, step.replace("_", " "))
        return f"{route_label} · {step_label} · {elapsed:.1f}s"

    return None


def format_engine_log_for_ui(raw: str) -> Optional[str]:
    """Map TSLib engine logs to short UI messages; None to skip."""
    msg = _strip_logger_prefix(raw)
    if not msg or _is_jvm_noise(msg):
        return None
    if msg.startswith("[SPARK-INIT]"):
        return _format_spark_init(msg[len("[SPARK-INIT]") :].strip())
    if msg.startswith("[TIMING]"):
        return _format_timing(msg[len("[TIMING]") :].strip())
    if msg.startswith("[ARIMA-TIMING]"):
        return _format_timing(msg[len("[ARIMA-TIMING]") :].strip())
    return None


class EngineLogHandler(logging.Handler):
    """Forward filtered TSLib engine logs into the Shiny execution log."""

    def __init__(self, app_state: reactive.Value) -> None:
        super().__init__(level=logging.INFO)
        self.app_state = app_state
        self._seen: Set[str] = set()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            ui_line = format_engine_log_for_ui(record.getMessage())
            if ui_line is None or ui_line in self._seen:
                return
            self._seen.add(ui_line)
            _append_exec_log_sync(self.app_state, ui_line)
        except Exception:
            pass


class EngineLogBridge:
    """Install/remove engine log handlers and quiet Spark JVM stderr."""

    def __init__(self, app_state: reactive.Value) -> None:
        self.app_state = app_state
        self._handlers: list[tuple[logging.Logger, EngineLogHandler]] = []
        self._stderr_filter: Optional["_FilteredStderr"] = None

    def install(self) -> None:
        self._stderr_filter = _FilteredStderr.install()
        for name in _ENGINE_LOGGER_NAMES:
            logger = logging.getLogger(name)
            handler = EngineLogHandler(self.app_state)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            self._handlers.append((logger, handler))

    def uninstall(self) -> None:
        for logger, handler in self._handlers:
            logger.removeHandler(handler)
        self._handlers.clear()
        if self._stderr_filter is not None:
            self._stderr_filter.restore()
            self._stderr_filter = None


class _FilteredStderr:
    """Filter known Spark/JVM startup noise from stderr."""

    _installed: Optional["_FilteredStderr"] = None

    def __init__(self) -> None:
        self._real = sys.stderr

    @classmethod
    def install(cls) -> "_FilteredStderr":
        if cls._installed is not None:
            return cls._installed
        filt = cls()
        sys.stderr = filt  # type: ignore[assignment]
        cls._installed = filt
        return filt

    def restore(self) -> None:
        if self._installed is self:
            sys.stderr = self._real
            _FilteredStderr._installed = None

    def write(self, data: str) -> int:
        if data and not _is_jvm_noise(data):
            return self._real.write(data)
        return len(data)

    def flush(self) -> None:
        self._real.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


@contextmanager
def engine_log_session(app_state: reactive.Value) -> Iterator[None]:
    bridge = EngineLogBridge(app_state)
    bridge.install()
    try:
        yield
    finally:
        bridge.uninstall()
