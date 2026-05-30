"""
Shared ARIMA (p, q) search ceilings by sample size — used by Spark workflow and linear auto_arima.

Matches ``ParallelARIMAWorkflow._determine_parameter_ranges`` auto_n policy.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def arima_auto_n_bounds(n_obs: int) -> Tuple[int, int]:
    """
    Return (max_p, max_q) from observation count only (auto_n caps before acf_pacf).

    - n < 500: max_p = max_q = 3
    - n >= 500: max_p = max_q = 5
    """
    n = int(n_obs)
    if n < 500:
        return 3, 3
    return 5, 5


def arima_auto_n_config(n_obs: int) -> Dict[str, Any]:
    """
    Full auto_n window/grid config (same buckets as ``ParallelARIMAWorkflow``).
    """
    n = int(n_obs)
    max_p, max_q = arima_auto_n_bounds(n)
    if n < 500:
        return {
            "max_p": max_p,
            "max_q": max_q,
            "num_sliding_windows": max(3, min(5, n // 100)),
            "num_fixed_windows": max(3, n // 150),
            "overlap_sliding": 0.3,
            "size_category": "small",
        }
    if n < 2000:
        # Cap at 5 sliding windows (same upper bound as small bucket): faster Spark
        # step with ~8 local cores and enough sub-samples for AICc selection.
        return {
            "max_p": max_p,
            "max_q": max_q,
            "num_sliding_windows": 5,
            "num_fixed_windows": max(4, n // 200),
            "overlap_sliding": 0.2,
            "size_category": "medium",
        }
    return {
        "max_p": max_p,
        "max_q": max_q,
        "num_sliding_windows": max(10, min(20, n // 150)),
        "num_fixed_windows": max(5, n // 250),
        "overlap_sliding": 0.15,
        "size_category": "large",
    }


def resolve_arima_search_bounds(
    n_obs: int,
    *,
    workflow: Optional[Any] = None,
    max_d_default: int = 2,
) -> Dict[str, int]:
    """
    Bounds for linear ``auto_arima`` aligned with the parallel workflow when available.

    After Spark fit, uses the workflow's final ``max_p`` / ``max_q`` (post acf_pacf / manual).
    Otherwise falls back to ``arima_auto_n_bounds(n_obs)``.
    """
    n = int(n_obs)
    max_d = int(max_d_default)
    if workflow is not None:
        max_d = int(getattr(workflow, "_d_max", max_d_default))
        cfg: Dict[str, Any] = {}
        if hasattr(workflow, "_config") and isinstance(getattr(workflow, "_config"), dict):
            cfg = workflow._config
        if not cfg.get("max_p") and not cfg.get("max_q"):
            cfg = (getattr(workflow, "results_", None) or {}).get("config", {}) or cfg
        mp = cfg.get("max_p")
        mq = cfg.get("max_q")
        if mp is not None and mq is not None:
            return {
                "max_p": int(mp),
                "max_q": int(mq),
                "max_d": max_d,
                "n_obs": n,
                "source": "parallel_workflow_config",
            }
    max_p, max_q = arima_auto_n_bounds(n)
    return {
        "max_p": max_p,
        "max_q": max_q,
        "max_d": max_d,
        "n_obs": n,
        "source": "auto_n",
    }
