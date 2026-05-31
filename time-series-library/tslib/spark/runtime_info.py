"""
Log Spark cluster / local parallelism when a session starts or is reused.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

_SPARK_LOGGER = logging.getLogger("tslib.spark")
_PREFIX = "[SPARK-INIT]"
_VERBOSE = os.environ.get("TSLIB_VERBOSE_TIMING", "").strip() in ("1", "true", "yes")


def _emit(message: str) -> None:
    _SPARK_LOGGER.info("%s", message)
    if _VERBOSE:
        print(message, flush=True)


def configure_quiet_spark(spark: Any) -> None:
    """Reduce Spark JVM and Py4J log noise after session creation."""
    try:
        spark.sparkContext.setLogLevel("ERROR")
    except Exception:
        pass
    for name in ("py4j", "py4j.clientserver", "py4j.java_gateway"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _conf_get(conf: Any, key: str, default: str = "") -> str:
    try:
        v = conf.get(key, default)
        return str(v) if v is not None else default
    except Exception:
        return default


def _parse_local_master_slots(master: str) -> Optional[int]:
    """Infer thread slots from master URL (local, local[*], local[8])."""
    if not master.startswith("local"):
        return None
    m = re.match(r"^local\[(\*|\d+)\]$", master)
    if not m:
        return os.cpu_count() if master == "local" else None
    token = m.group(1)
    if token == "*":
        return os.cpu_count()
    try:
        return int(token)
    except ValueError:
        return None


def describe_spark_runtime(spark: Any) -> Dict[str, Any]:
    """Collect master, parallelism and executor-related config for logging."""
    sc = spark.sparkContext
    conf = sc.getConf()
    master = str(sc.master)
    default_parallelism = int(sc.defaultParallelism)
    app_name = str(sc.appName)
    deploy_mode = _conf_get(conf, "spark.submit.deployMode", "client")

    executor_instances = _conf_get(conf, "spark.executor.instances")
    executor_cores = _conf_get(conf, "spark.executor.cores")
    driver_memory = _conf_get(conf, "spark.driver.memory")
    executor_memory = _conf_get(conf, "spark.executor.memory")

    local_slots = _parse_local_master_slots(master)
    is_local = master.startswith("local")

    return {
        "master": master,
        "app_name": app_name,
        "deploy_mode": deploy_mode,
        "default_parallelism": default_parallelism,
        "is_local": is_local,
        "local_master_slots": local_slots,
        "executor_instances": executor_instances or None,
        "executor_cores": executor_cores or None,
        "driver_memory": driver_memory or None,
        "executor_memory": executor_memory or None,
        "cpu_count_os": os.cpu_count(),
    }


def log_spark_runtime_info(
    spark: Any,
    *,
    source: str = "ensure_spark_session",
    reused: bool = False,
) -> Dict[str, Any]:
    """
    Emit Spark runtime summary to logger ``tslib.spark``.

    Compact mode (default): one line on new sessions; silent when reused.
    """
    info = describe_spark_runtime(spark)
    master = info["master"]
    dp = info["default_parallelism"]

    if not _VERBOSE:
        if reused:
            return info
        slots = info["local_master_slots"] or dp
        drv = info["driver_memory"] or "—"
        exe = info["executor_memory"] or "—"
        _emit(f"{_PREFIX} Spark · {master} · {slots} hilos · mem {drv}/{exe}")
        return info

    lines = [
        f"{_PREFIX} source={source} session_reused={reused}",
        f"{_PREFIX}   app={info['app_name']}  master={master}  deploy={info['deploy_mode']}",
        f"{_PREFIX}   defaultParallelism={dp}  (máx. particiones paralelas típicas en mapInPandas)",
    ]

    if info["is_local"]:
        slots = info["local_master_slots"]
        cpu = info["cpu_count_os"]
        if slots is not None:
            lines.append(
                f"{_PREFIX}   modo local: master limita a ~{slots} slot(s); "
                f"CPU lógicas OS={cpu}"
            )
        else:
            lines.append(f"{_PREFIX}   modo local; CPU lógicas OS={cpu}")
        lines.append(
            f"{_PREFIX}   nota: en local[*] no hay workers remotos; "
            "Spark usa threads en la misma JVM"
        )
    else:
        if info["executor_instances"]:
            lines.append(
                f"{_PREFIX}   executors={info['executor_instances']}  "
                f"cores/executor={info['executor_cores'] or '(default)'}"
            )
        else:
            lines.append(
                f"{_PREFIX}   cluster: revisa UI del cluster o "
                "spark.executor.instances / spark.executor.cores"
            )

    if info["driver_memory"] or info["executor_memory"]:
        lines.append(
            f"{_PREFIX}   memoria driver={info['driver_memory'] or '—'}  "
            f"executor={info['executor_memory'] or '—'}"
        )

    for line in lines:
        _emit(line)

    return info


def log_spark_workflow_windows(
    *,
    n_obs: int,
    grid_mode: str,
    d: int,
    max_p: int,
    max_q: int,
    num_sliding_config: int,
    num_fixed_config: int,
    overlap_sliding: float,
    sliding_windows_count: int,
    fixed_windows_count: int,
    num_combinations: int,
    execution_mode: str = "spark",
    spark: Any = None,
    order: Optional[Tuple[int, int, int]] = None,
) -> None:
    """
    Log sliding/fixed window counts and grid size (same ``[SPARK-INIT]`` channel).

    Call after windows are materialized in ``ParallelARIMAWorkflow.fit``.
    """
    total_sliding_fits = int(sliding_windows_count) * int(num_combinations)
    order_str = f" · orden ARIMA{order}" if order is not None else ""
    mode_label = "secuencial" if execution_mode == "sequential" else "spark"

    if not _VERBOSE:
        _emit(
            f"{_PREFIX} Rejilla · {n_obs} obs · {num_combinations} órdenes · "
            f"~{total_sliding_fits} ajustes · {mode_label}{order_str}"
        )
        return

    lines = [
        f"{_PREFIX} ventanas | n_obs={n_obs}  grid_mode={grid_mode}  d={d}  "
        f"max_p={max_p}  max_q={max_q}",
        f"{_PREFIX} ventanas | deslizantes: config={num_sliding_config}  "
        f"generadas={sliding_windows_count}  solape={overlap_sliding}",
        f"{_PREFIX} ventanas | fijas (backtest/diagnóstico): config={num_fixed_config}  "
        f"generadas={fixed_windows_count}",
        f"{_PREFIX} ventanas | combinaciones (p,d,q)={num_combinations}  "
        f"ajustes paso 5-7 ≈ {total_sliding_fits} "
        f"({sliding_windows_count}×{num_combinations})",
    ]
    if order is not None:
        lines.append(f"{_PREFIX} ventanas | orden preliminar tras selección global: ARIMA{order}")

    if execution_mode == "spark" and spark is not None:
        try:
            dp = int(spark.sparkContext.defaultParallelism)
            part_sliding = max(1, min(sliding_windows_count, dp))
            part_fixed = max(1, min(fixed_windows_count, dp))
            lines.append(
                f"{_PREFIX} ventanas | particiones Spark estimadas: "
                f"sliding_fit≈{part_sliding}  backtest/diag≈{part_fixed} "
                f"(min(ventanas, defaultParallelism={dp}))"
            )
        except Exception:
            pass
    elif execution_mode == "sequential":
        lines.append(
            f"{_PREFIX} ventanas | ejecución secuencial (sin repartition Spark)"
        )

    for line in lines:
        _emit(line)
