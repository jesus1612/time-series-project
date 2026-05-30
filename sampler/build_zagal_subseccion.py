#!/usr/bin/env python3
"""
Build a single-station, single-pollutant daily slice from zagal_csv.csv for demos.

The source file is long-format: one row per (fecha, station, elemento). Picking one
(station, elemento) yields one row per day — ready for time-series tests.

Usage:
  python3 sampler/build_zagal_subseccion.py
  python3 sampler/build_zagal_subseccion.py --station MER --elemento O3
  python3 sampler/build_zagal_subseccion.py --last-n 300 --out datasets/zagal_n300.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    src = root / "datasets" / "zagal_csv.csv"
    dst = root / "datasets" / "zagal_subseccion.csv"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--station", default="CES", help="Station code (e.g. CES, MER, PED)")
    ap.add_argument("--elemento", default="O3", help="Pollutant code (e.g. O3, PM25, NO2)")
    ap.add_argument("--out", type=Path, default=dst, help="Output CSV path")
    ap.add_argument(
        "--last-n",
        type=int,
        default=None,
        help="Keep only the last N daily rows after sort/dedupe (chronological tail)",
    )
    args = ap.parse_args()

    station_want = args.station.strip().upper()
    elem_want = args.elemento.strip()

    if not src.is_file():
        raise SystemExit(f"Missing source file: {src}")

    rows_out: list[dict[str, str]] = []
    with src.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise SystemExit("Empty or invalid CSV header")
        for row in reader:
            if row.get("station", "").strip().upper() != station_want:
                continue
            if row.get("elemento", "").strip() != elem_want:
                continue
            rows_out.append(row)

    if not rows_out:
        raise SystemExit(
            f"No rows for station={station_want!r} elemento={elem_want!r}. "
            "Try e.g. --station CES --elemento O3"
        )

    # Stable chronological order
    def sort_key(r: dict[str, str]) -> tuple:
        return (r.get("fecha") or "",)

    rows_out.sort(key=sort_key)

    # Dedupe by fecha (keep last if any duplicate keys)
    by_date: dict[str, dict[str, str]] = {}
    for r in rows_out:
        by_date[r["fecha"]] = r
    rows_final = [by_date[k] for k in sorted(by_date.keys())]

    if args.last_n is not None:
        n = int(args.last_n)
        if n <= 0:
            raise SystemExit("--last-n must be positive")
        if len(rows_final) < n:
            print(
                f"  ⚠ only {len(rows_final)} unique days available; "
                f"requested last-n={n}"
            )
        else:
            rows_final = rows_final[-n:]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows_final)

    print(
        f"Wrote {len(rows_final)} rows -> {args.out}\n"
        f"  filter: station={station_want}, elemento={elem_want}\n"
        f"  date range: {rows_final[0]['fecha']} .. {rows_final[-1]['fecha']}"
    )


if __name__ == "__main__":
    main()
