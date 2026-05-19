#!/usr/bin/env python3
"""One-off: sort zagal_csv.csv by Fecha (chronological) for sampler use."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    default_in = root / "datasets" / "zagal_csv.csv"
    p = argparse.ArgumentParser(description="Sort zagal CSV by Fecha")
    p.add_argument("--in", dest="inp", default=str(default_in), help="Input CSV")
    p.add_argument("--out", default=None, help="Output CSV (default: overwrite --in)")
    args = p.parse_args()

    inp = Path(args.inp)
    out = Path(args.out) if args.out else inp
    tmp = out.with_suffix(out.suffix + ".sorted.tmp")

    df = pd.read_csv(inp, parse_dates=["Fecha"])
    df = df.sort_values(["Fecha", "station", "elemento"], kind="mergesort").reset_index(drop=True)
    df["Fecha"] = df["Fecha"].dt.strftime("%Y-%m-%d")
    df.to_csv(tmp, index=False)
    tmp.replace(out)
    print(f"Sorted {len(df):,} rows → {out}")


if __name__ == "__main__":
    main()
