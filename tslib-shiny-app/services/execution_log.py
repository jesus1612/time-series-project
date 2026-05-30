"""Simple execution log helpers for the Shiny wizard."""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from shiny import reactive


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


async def push_exec_log(
    app_state: reactive.Value,
    message: str,
    *,
    flush: bool = True,
    delay_s: float = 0.05,
) -> None:
    st = app_state.get().copy()
    logs = list(st.get("execution_log") or [])
    logs.append(message)
    st["execution_log"] = logs
    app_state.set(st)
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
