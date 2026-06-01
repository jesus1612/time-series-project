#!/usr/bin/env python3
"""
Generate three CSVs that trigger each data-quality block in the Shiny app.

Each file includes column ``m`` (clean series) and ``y`` (column under test with the defect)
so you can switch value columns in the app and see pass vs fail.

Run from repo root:
  python3 sampler/generate_validation_block_datasets.py
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "datasets"
BASE_CSV = OUT / "arima_eval_benchmark.csv"
N_BASE = 120
FIELDNAMES = ("date", "y", "m")
MIN_SERIES_LENGTH = 50


def _load_base(n: int = N_BASE) -> list[dict[str, str]]:
    if not BASE_CSV.is_file():
        raise FileNotFoundError(f"Missing base series: {BASE_CSV}")
    rows: list[dict[str, str]] = []
    with BASE_CSV.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= n:
                break
            rows.append({"date": row["date"], "y": row["y"], "m": row["y"]})
    return rows


def _write(name: str, rows: list[dict[str, str]]) -> None:
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path} ({len(rows)} rows)")


def block_missing_nan(n: int = N_BASE) -> list[dict[str, str]]:
    """Empty cells in y; m stays complete."""
    rows = _load_base(n)
    for idx in (10, 25, 40, 55, 70):
        if idx < len(rows):
            rows[idx]["y"] = ""
    return rows


def block_corrupt_nonnumeric(n: int = N_BASE) -> list[dict[str, str]]:
    """Invalid text / inf in y; m stays numeric."""
    rows = _load_base(n)
    corrupt: dict[int, str] = {
        8: "N/A",
        22: "ERROR_SENSOR",
        37: "--",
        51: "no_data",
        66: str(math.inf),
        88: str(-math.inf),
    }
    for idx, val in corrupt.items():
        if idx < len(rows):
            rows[idx]["y"] = val
    return rows


def block_series_too_short() -> list[dict[str, str]]:
    """Fewer rows than app minimum (50 observations)."""
    return _load_base(MIN_SERIES_LENGTH - 1)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _write("validation_block_missing_nan.csv", block_missing_nan())
    _write("validation_block_corrupt.csv", block_corrupt_nonnumeric())
    _write("validation_block_too_short.csv", block_series_too_short())


if __name__ == "__main__":
    main()
