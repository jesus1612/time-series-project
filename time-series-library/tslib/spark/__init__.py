"""
PySpark integration module for distributed time series analysis.

This module provides Spark-native implementations of core TSLib algorithms
for large-scale workloads across a Spark cluster. All classes in this
package require PySpark >= 3.4.0 and Java 17+.

Available components (when PySpark is installed)
-------------------------------------------------
Parallel workflows:
    GenericParallelProcessor — AR, MA, ARMA, and ARIMA on many series (Pandas UDF)
    ParallelARIMAWorkflow  — full 11-step parallel batch ARIMA workflow
    ParallelSARIMAWorkflow  — full parallel SARIMA workflow (seasonal extension)
    ParallelARWorkflow     — parallel classic AR(p) workflow (same methodology, q=0)
    ParallelMAWorkflow     — parallel classic MA(q) workflow (same methodology, p=0)
    ParallelARMAWorkflow   — parallel classic ARMA(p,q) on stationary data (d=0 in model)

Session policy:
    ensure_spark_session — verify PySpark, validate or start SparkSession (master, spark_config)

To check whether PySpark is ready:

    from tslib.spark import check_spark_availability
    if check_spark_availability():
        from tslib.spark import ParallelARIMAWorkflow
"""

from ..utils.checks import check_spark_availability
from .ensure import DISTRIBUTED_REQUIRES_SPARK, ensure_spark_session

# Driver-only workflows (no Spark session required)
try:
    from .parallel_arima_workflow import SequentialARIMAWorkflow
except ImportError:
    SequentialARIMAWorkflow = None  # type: ignore[misc, assignment]

try:
    from .parallel_ar_workflow import SequentialARWorkflow
except ImportError:
    SequentialARWorkflow = None  # type: ignore[misc, assignment]

try:
    from .parallel_ma_workflow import SequentialMAWorkflow
except ImportError:
    SequentialMAWorkflow = None  # type: ignore[misc, assignment]

try:
    from .parallel_arma_workflow import SequentialARMAWorkflow
except ImportError:
    SequentialARMAWorkflow = None  # type: ignore[misc, assignment]

try:
    from .parallel_sarima_workflow import SequentialSARIMAWorkflow
except ImportError:
    SequentialSARIMAWorkflow = None  # type: ignore[misc, assignment]

_SEQUENTIAL_EXPORTS = [
    name
    for name, sym in (
        ("SequentialARIMAWorkflow", SequentialARIMAWorkflow),
        ("SequentialARWorkflow", SequentialARWorkflow),
        ("SequentialMAWorkflow", SequentialMAWorkflow),
        ("SequentialARMAWorkflow", SequentialARMAWorkflow),
        ("SequentialSARIMAWorkflow", SequentialSARIMAWorkflow),
    )
    if sym is not None
]

# Guard everything behind a runtime availability check so the rest of TSLib
# remains importable without PySpark installed.
if check_spark_availability():
    from .parallel_arima_workflow import ParallelARIMAWorkflow
    from .parallel_sarima_workflow import ParallelSARIMAWorkflow, SequentialSARIMAWorkflow
    from .parallel_ar_workflow import ParallelARWorkflow, SequentialARWorkflow
    from .parallel_ma_workflow import ParallelMAWorkflow, SequentialMAWorkflow
    from .parallel_arma_workflow import ParallelARMAWorkflow, SequentialARMAWorkflow
    from .parallel_processor import GenericParallelProcessor

    __all__ = [
        "check_spark_availability",
        "ensure_spark_session",
        "DISTRIBUTED_REQUIRES_SPARK",
        "ParallelARIMAWorkflow",
        "SequentialARIMAWorkflow",
        "SequentialARWorkflow",
        "SequentialMAWorkflow",
        "SequentialARMAWorkflow",
        "SequentialSARIMAWorkflow",
        "ParallelSARIMAWorkflow",
        "ParallelARWorkflow",
        "ParallelMAWorkflow",
        "ParallelARMAWorkflow",
        "GenericParallelProcessor",
    ]
else:
    __all__ = [
        "check_spark_availability",
        "ensure_spark_session",
        "DISTRIBUTED_REQUIRES_SPARK",
    ]
    __all__.extend(_SEQUENTIAL_EXPORTS)
