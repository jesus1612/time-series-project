#!/usr/bin/env python3
"""One-off: sort zagal_csv.csv by fecha (chronological) for sampler / TSLib use."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

_DATE_COL_ALIASES = ("fecha", "Fecha", "date", "Date")


def _resolve_date_col(columns: pd.Index) -> str:
    lower = {str(c).lower(): str(c) for c in columns}
    if "fecha" in lower:
        return lower["fecha"]
    for alias in _DATE_COL_ALIASES:
        if alias in columns:
            return str(alias)
    raise ValueError(f"No date column found; expected one of {_DATE_COL_ALIASES}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    default_in = root / "datasets" / "zagal_csv.csv"
    p = argparse.ArgumentParser(description="Sort zagal CSV by fecha (YYYY-MM-DD)")
    p.add_argument("--in", dest="inp", default=str(default_in), help="Input CSV")
    p.add_argument("--out", default=None, help="Output CSV (default: overwrite --in)")
    args = p.parse_args()

    inp = Path(args.inp)
    out = Path(args.out) if args.out else inp
    tmp = out.with_suffix(out.suffix + ".sorted.tmp")

    date_col = _resolve_date_col(pd.read_csv(inp, nrows=0).columns)
    df = pd.read_csv(inp, parse_dates=[date_col])
    if date_col != "fecha":
        df = df.rename(columns={date_col: "fecha"})

    value_cols = [c for c in df.columns if c != "fecha"]
    df = df.sort_values(["fecha", "station", "elemento"], kind="mergesort").reset_index(drop=True)
    df["fecha"] = df["fecha"].dt.strftime("%Y-%m-%d")
    df = df[["fecha", *value_cols]]
    df.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"Sorted {len(df):,} rows → {out} (column fecha first, YYYY-MM-DD)")


if __name__ == "__main__":
    main()
