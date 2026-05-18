"""
Chunked CSV ingestion and validation for large local files.

Reads CSV in blocks to avoid loading the full file into a single DataFrame.
Comments in English per project convention.
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pandas as pd

from tslib.preprocessing.constants import DEFAULT_MIN_SERIES_LENGTH
from tslib.preprocessing.validation import DataValidator

from services.tslib_service import _validator_issue_to_spanish


DEFAULT_SAMPLE_ROWS = 5000
DEFAULT_CHUNKSIZE = 100_000
DIAGNOSTIC_SAMPLE_CAP = 8000


def _coerce_numeric_series(series: pd.Series) -> pd.Series:
    """Match tslib_shiny TSLibService.convert_to_numeric behavior for a single column."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    t = series.astype(str)
    t = t.str.replace("$", "", regex=False)
    t = t.str.replace(",", "", regex=False)
    t = t.str.replace("%", "", regex=False)
    t = t.str.strip()
    return pd.to_numeric(t, errors="coerce")


def inspect_csv_path(
    path: str,
    *,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> Dict[str, Any]:
    """
    Load a head sample and file metadata without scanning the full file.

    Returns keys: sample_df, columns, file_size_bytes, path (resolved str).
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Not a file or missing: {p}")
    if p.suffix.lower() != ".csv":
        raise ValueError("Chunked mode supports .csv only in this version.")
    sample_df = pd.read_csv(p, nrows=int(sample_rows))
    size = p.stat().st_size
    return {
        "sample_df": sample_df,
        "columns": list(sample_df.columns),
        "file_size_bytes": int(size),
        "path": str(p),
    }


def validate_value_column_by_chunks(
    path: str,
    column: str,
    *,
    chunksize: int = DEFAULT_CHUNKSIZE,
    validator: Optional[DataValidator] = None,
) -> Dict[str, Any]:
    """
    Scan the entire CSV in chunks; validate the value column with app rules:
    - No NaN after numeric coercion (same strict policy as TSLibService.validate_data).
    - No infinite values.
    - Total row count >= DEFAULT_MIN_SERIES_LENGTH.
    - DataValidator diagnostics on a prefix sample (up to DIAGNOSTIC_SAMPLE_CAP points).

    Returns a dict compatible with merging into validation_report:
    valid, messages, warnings, quality_report, length, chunk_summary, runtime_warnings.
    """
    val = validator or DataValidator()
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Not a file or missing: {p}")

    total_rows = 0
    nan_count = 0
    inf_count = 0
    diagnostic_buf: List[float] = []

    messages: List[str] = []
    warnings: List[str] = []

    try:
        reader = pd.read_csv(p, chunksize=int(chunksize))
    except Exception as e:
        return {
            "valid": False,
            "messages": [f"Error leyendo CSV por bloques: {e}"],
            "warnings": [],
            "quality_report": {},
            "length": 0,
            "chunk_summary": {},
            "runtime_warnings": [],
        }

    for chunk in reader:
        if column not in chunk.columns:
            return {
                "valid": False,
                "messages": [
                    f"La columna «{column}» no está en este bloque del CSV "
                    f"(columnas: {list(chunk.columns)[:12]}{'…' if len(chunk.columns) > 12 else ''})."
                ],
                "warnings": [],
                "quality_report": {},
                "length": 0,
                "chunk_summary": {},
                "runtime_warnings": [],
            }
        ser = _coerce_numeric_series(chunk[column])
        arr = ser.to_numpy(dtype=float, copy=False)
        nan_count += int(np.isnan(arr).sum())
        inf_count += int(np.isinf(arr).sum())
        n = len(arr)
        total_rows += n

        need = DIAGNOSTIC_SAMPLE_CAP - len(diagnostic_buf)
        if need > 0:
            take = min(need, n)
            # Only finite values for diagnostic sample (validator expects finite floats)
            head = arr[:take]
            mask = np.isfinite(head)
            finite = head[mask]
            for v in finite.tolist():
                if len(diagnostic_buf) >= DIAGNOSTIC_SAMPLE_CAP:
                    break
                diagnostic_buf.append(float(v))

    if total_rows < DEFAULT_MIN_SERIES_LENGTH:
        messages.append(
            f"Serie demasiado corta: {total_rows} filas < mínimo {DEFAULT_MIN_SERIES_LENGTH}."
        )

    if nan_count > 0:
        messages.insert(
            0,
            "Dataset contiene datos faltantes o no numéricos en la columna de valores. "
            "Completa o corrige el CSV antes de continuar.",
        )

    if inf_count > 0:
        messages.append("Se detectaron valores infinitos en la columna de valores.")

    vr: Dict[str, Any]
    if len(diagnostic_buf) >= DEFAULT_MIN_SERIES_LENGTH:
        d = np.asarray(diagnostic_buf, dtype=float)
        vr = val.validate(d)
        for w in vr.get("warnings", []) or []:
            if w not in warnings:
                warnings.append(str(w))
        for issue in vr.get("issues", []) or []:
            msg = _validator_issue_to_spanish(str(issue))
            if msg not in messages:
                messages.append(msg)
    elif diagnostic_buf:
        vr = {
            "is_valid": True,
            "issues": [],
            "warnings": [],
            "recommendations": [],
            "data_info": {"length": len(diagnostic_buf)},
            "diagnostics": {},
        }
    else:
        vr = {
            "is_valid": False,
            "issues": ["No hay muestra diagnóstica (columna vacía o todo inválido)."],
            "warnings": [],
            "recommendations": [],
            "data_info": {},
            "diagnostics": {},
        }

    tslib_ok = bool(vr.get("is_valid", False))
    if nan_count > 0 or inf_count > 0 or total_rows < DEFAULT_MIN_SERIES_LENGTH:
        tslib_ok = False

    if not tslib_ok and not messages:
        messages.insert(0, "✗ Los datos no pasan la validación de TSLib (modo chunks).")
    elif not tslib_ok:
        messages.insert(0, "✗ Los datos no pasan la validación de TSLib")

    is_valid = (
        tslib_ok
        and nan_count == 0
        and inf_count == 0
        and total_rows >= DEFAULT_MIN_SERIES_LENGTH
    )

    chunk_summary = {
        "total_rows": total_rows,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "chunksize": int(chunksize),
        "file_size_bytes": int(p.stat().st_size),
    }

    return {
        "valid": is_valid,
        "messages": messages,
        "warnings": warnings,
        "quality_report": vr,
        "length": total_rows,
        "chunk_summary": chunk_summary,
        "runtime_warnings": [],
    }


def load_value_column_tail(
    path: str,
    column: str,
    *,
    tail_max: int,
    chunksize: int = DEFAULT_CHUNKSIZE,
) -> np.ndarray:
    """
    Stream the CSV and keep only the last `tail_max` finite numeric observations
    from `column` (after the same coercion as validation).
    """
    p = Path(path).expanduser().resolve()
    buf: Deque[float] = deque(maxlen=int(tail_max))

    for chunk in pd.read_csv(p, chunksize=int(chunksize), usecols=[column]):
        ser = _coerce_numeric_series(chunk[column])
        arr = ser.to_numpy(dtype=float, copy=False)
        for v in arr:
            if np.isfinite(v):
                buf.append(float(v))

    return np.asarray(list(buf), dtype=float)
