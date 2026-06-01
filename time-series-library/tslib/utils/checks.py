"""Optional dependency checks."""

from __future__ import annotations


def check_spark_availability() -> bool:
    """Return True when PySpark is importable."""
    try:
        import pyspark  # noqa: F401

        return True
    except ImportError:
        return False
