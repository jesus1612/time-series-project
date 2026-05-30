#!/usr/bin/env python3
"""
Build ~10 single-series CSV slices from zagal_csv.csv for ARIMA / TSLib validation.

Each output file is one (station, elemento) with one row per day (PromedioDia, etc.),
optionally trimmed to a target length (last N observations).

Usage (from repo root or sampler/):
  python3 sampler/generate_zagal_validation_sets.py
  python3 sampler/generate_zagal_validation_sets.py --dry-run
  python3 sampler/generate_zagal_validation_sets.py --list-series
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional


@dataclass(frozen=True)
class ValidationSpec:
    """One validation export: unique id + filter + optional tail slice."""

    test_id: str
    station: str
    elemento: str
    target_n: Optional[int]
    slice_mode: Literal["all", "last", "first"] = "last"
    note: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.station.strip().upper(), self.elemento.strip())

    @property
    def filename(self) -> str:
        n_part = f"n{self.target_n}" if self.target_n else "full"
        return f"zagal_val_{self.test_id}_{self.station.lower()}_{self.elemento.lower()}_{n_part}.csv"


# Curated panel: lengths, pollutants, lat/lon/alt spread (CDMX air quality network).
DEFAULT_SPECS: list[ValidationSpec] = [
    ValidationSpec(
        "01",
        "CES",
        "O3",
        None,
        "all",
        "Baseline ~1074 días (misma familia que zagal_subseccion.csv).",
    ),
    ValidationSpec(
        "02",
        "MER",
        "O3",
        600,
        "last",
        "Serie larga recortada a 600 — estación central, O3.",
    ),
    ValidationSpec(
        "03",
        "PED",
        "NO2",
        500,
        "last",
        "500 días, NO2, latitud sur (PED).",
    ),
    ValidationSpec(
        "04",
        "AJU",
        "O3",
        200,
        "last",
        "Corta (200) — latitud ~19.15 (sur del valle).",
    ),
    ValidationSpec(
        "05",
        "CUT",
        "O3",
        500,
        "last",
        "500 días — latitud ~19.72 (norte), O3.",
    ),
    ValidationSpec(
        "06",
        "CUA",
        "O3",
        600,
        "last",
        "600 días — alta altitud (CUA ~2704 m), O3.",
    ),
    ValidationSpec(
        "07",
        "MON",
        "PM25",
        None,
        "all",
        "Partículas PM2.5, ventana reciente ~1007 días (sin recorte).",
    ),
    ValidationSpec(
        "08",
        "ARA",
        "SO2",
        None,
        "all",
        "SO2 serie natural corta (~585 días, 2008–2010).",
    ),
    ValidationSpec(
        "09",
        "CHO",
        "CO",
        200,
        "last",
        "CO, 200 últimos días — longitud mínima para grids chicos.",
    ),
    ValidationSpec(
        "10",
        "ACO",
        "PM25",
        None,
        "all",
        "PM2.5 ~930 días, longitud media-oriente (lon ~-98.91).",
    ),
    ValidationSpec(
        "11",
        "CES",
        "O3",
        300,
        "last",
        "CES O3 — últimos 300 días (comparable a subsección, bucket small).",
    ),
    ValidationSpec(
        "12",
        "CES",
        "O3",
        400,
        "last",
        "CES O3 — últimos 400 días (entre 300 y subsección ~1074).",
    ),
]


def _scan_series_index(src: Path) -> list[dict[str, object]]:
    """Count unique dates per (station, elemento) without loading full CSV into RAM."""
    from collections import defaultdict

    date_sets: dict[tuple[str, str], set[str]] = defaultdict(set)
    meta: dict[tuple[str, str], dict[str, str]] = {}

    with src.open(newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            key = (row.get("station", "").strip().upper(), row.get("elemento", "").strip())
            if not key[0] or not key[1]:
                continue
            date_sets[key].add(row.get("fecha", ""))
            if key not in meta:
                meta[key] = {
                    "latitude": row.get("latitude", ""),
                    "longitude": row.get("longitude", ""),
                    "altitud": row.get("altitud", ""),
                }

    out: list[dict[str, object]] = []
    for key, dates in date_sets.items():
        sorted_dates = sorted(d for d in dates if d)
        out.append(
            {
                "station": key[0],
                "elemento": key[1],
                "n_days": len(sorted_dates),
                "fecha_min": sorted_dates[0] if sorted_dates else "",
                "fecha_max": sorted_dates[-1] if sorted_dates else "",
                **meta[key],
            }
        )
    out.sort(key=lambda r: (-int(r["n_days"]), str(r["station"]), str(r["elemento"])))
    return out


def _load_series_rows(src: Path, keys: set[tuple[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    """Single pass over source; keep rows for requested (station, elemento) keys."""
    buckets: dict[tuple[str, str], list[dict[str, str]]] = {k: [] for k in keys}
    with src.open(newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise SystemExit("Invalid CSV: missing header")
        for row in reader:
            key = (row.get("station", "").strip().upper(), row.get("elemento", "").strip())
            if key in buckets:
                buckets[key].append(row)
    return buckets


def _dedupe_sort_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    by_date: dict[str, dict[str, str]] = {}
    for r in rows:
        fecha = r.get("fecha") or ""
        if fecha:
            by_date[fecha] = r
    return [by_date[k] for k in sorted(by_date.keys())]


def _apply_slice(
    rows: list[dict[str, str]],
    target_n: Optional[int],
    mode: Literal["all", "last", "first"],
) -> list[dict[str, str]]:
    if target_n is None or mode == "all":
        return rows
    n = int(target_n)
    if n <= 0:
        return rows
    if len(rows) <= n:
        return rows
    if mode == "last":
        return rows[-n:]
    if mode == "first":
        return rows[:n]
    return rows


def _write_series_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _build_manifest_row(
    spec: ValidationSpec,
    rows: list[dict[str, str]],
    out_path: Path,
) -> dict[str, object]:
    r0 = rows[0] if rows else {}
    return {
        "test_id": spec.test_id,
        "filename": out_path.name,
        "station": spec.station.upper(),
        "elemento": spec.elemento,
        "target_n": spec.target_n,
        "slice_mode": spec.slice_mode,
        "n_rows": len(rows),
        "fecha_min": r0.get("fecha", ""),
        "fecha_max": rows[-1].get("fecha", "") if rows else "",
        "latitude": float(r0.get("latitude") or 0),
        "longitude": float(r0.get("longitude") or 0),
        "altitud": float(r0.get("altitud") or 0),
        "note": spec.note,
        "value_column": "PromedioDia",
    }


def generate(
    src: Path,
    out_dir: Path,
    specs: list[ValidationSpec],
    dry_run: bool = False,
) -> list[dict[str, object]]:
    keys = {s.key for s in specs}

    if dry_run:
        index = _scan_series_index(src)
        by_key = {(r["station"], r["elemento"]): r for r in index}
        manifest: list[dict[str, object]] = []
        for spec in specs:
            info = by_key.get(spec.key)
            avail = int(info["n_days"]) if info else 0
            would = spec.target_n if spec.slice_mode != "all" and spec.target_n else avail
            if spec.target_n and spec.slice_mode != "all":
                would = min(spec.target_n, avail)
            manifest.append(
                {
                    "test_id": spec.test_id,
                    "filename": spec.filename,
                    "station": spec.station,
                    "elemento": spec.elemento,
                    "available_n": avail,
                    "would_export_n": would,
                    "ok": info is not None and (spec.target_n is None or avail >= min(spec.target_n, 50)),
                    "note": spec.note,
                }
            )
        return manifest

    buckets = _load_series_rows(src, keys)
    fieldnames = [
        "fecha",
        "station",
        "elemento",
        "latitude",
        "longitude",
        "altitud",
        "PromedioDia",
        "MaximoDia",
        "MinimoDia",
    ]

    manifest_rows: list[dict[str, object]] = []
    for spec in specs:
        raw = buckets.get(spec.key, [])
        if not raw:
            raise SystemExit(
                f"No data for test {spec.test_id}: station={spec.station!r} elemento={spec.elemento!r}"
            )
        ordered = _dedupe_sort_rows(raw)
        sliced = _apply_slice(ordered, spec.target_n, spec.slice_mode)
        if spec.target_n and len(sliced) < spec.target_n:
            print(
                f"  ⚠ test {spec.test_id}: pedidos {spec.target_n}, "
                f"solo hay {len(sliced)} días únicos"
            )
        out_path = out_dir / spec.filename
        _write_series_csv(out_path, sliced, fieldnames)
        manifest_rows.append(_build_manifest_row(spec, sliced, out_path))
        print(
            f"  ✓ {spec.test_id} -> {out_path.name} "
            f"({len(sliced)} rows, {spec.station}/{spec.elemento})"
        )

    manifest_csv = out_dir / "zagal_validation_manifest.csv"
    manifest_json = out_dir / "zagal_validation_manifest.json"
    if manifest_rows:
        with manifest_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            w.writeheader()
            w.writerows(manifest_rows)
        with manifest_json.open("w", encoding="utf-8") as f:
            json.dump(manifest_rows, f, indent=2, ensure_ascii=False)
        print(f"\nManifest: {manifest_csv}")

    return manifest_rows


def main() -> None:
    root = Path(__file__).resolve().parent
    src = root / "datasets" / "zagal_csv.csv"
    out_dir = root / "datasets" / "zagal_validation"

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=src, help="Source zagal_csv.csv")
    ap.add_argument("--out-dir", type=Path, default=out_dir, help="Output directory")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print planned exports (no files written)",
    )
    ap.add_argument(
        "--list-series",
        action="store_true",
        help="Print (station, elemento) counts from source and exit",
    )
    args = ap.parse_args()

    if not args.src.is_file():
        raise SystemExit(f"Missing source: {args.src}")

    if args.list_series:
        index = _scan_series_index(args.src)
        print(f"{'station':8} {'elemento':6} {'n_days':>6}  lat        lon        alt")
        for r in index[:40]:
            print(
                f"{r['station']:8} {r['elemento']:6} {r['n_days']:6}  "
                f"{r['latitude']:10} {r['longitude']:10} {r['altitud']}"
            )
        print(f"... total series: {len(index)}")
        return

    print(f"Source: {args.src}")
    print(f"Output: {args.out_dir}")
    print(f"Tests:  {len(DEFAULT_SPECS)}\n")

    if args.dry_run:
        print("DRY RUN — planned exports:\n")
        plan = generate(args.src, args.out_dir, DEFAULT_SPECS, dry_run=True)
        for row in plan:
            flag = "OK" if row.get("ok") else "WARN"
            print(
                f"  [{flag}] {row['test_id']} {row['filename']}: "
                f"avail={row['available_n']} export≈{row['would_export_n']} — {row['note']}"
            )
        return

    generate(args.src, args.out_dir, DEFAULT_SPECS, dry_run=False)
    print("\nDone. Use PromedioDia as the series column in the Shiny app / benchmarks.")


if __name__ == "__main__":
    main()
