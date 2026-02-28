#!/usr/bin/env python3
"""
Generate a GEQDSK file from a TRANSP CDF for a given shot/run.

Usage:
    python scripts/generate_geqdsk.py --run 121123B12 [--output path] [--time-index N]
    python scripts/generate_geqdsk.py --shot 121123 --run-id B12 [--output path]

The script locates the CDF in the TRANSP archive, extracts equilibrium at the
specified time index, and writes a GEQDSK file using transpai.io.write_geqdsk_file.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_repo = Path(__file__).resolve().parents[1]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

from transpai.explorer import search_transp_archive, select_run
from transpai.visualizer import extract_equilibrium_from_cdf
from transpai.io import write_geqdsk_file


def parse_run(run_spec: str) -> tuple[int, str]:
    """Parse '121123B12' -> (121123, 'B12')."""
    m = re.match(r"^(\d+)([A-Za-z]\d*)$", run_spec.strip())
    if not m:
        raise ValueError(f"Invalid run spec '{run_spec}'. Expected format: SHOTRUNID (e.g. 121123B12)")
    return int(m.group(1)), m.group(2)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate GEQDSK from TRANSP CDF for a shot/run."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--run",
        type=str,
        help="Combined shot+run (e.g. 121123B12)",
    )
    group.add_argument(
        "--shot",
        type=int,
        help="Shot number (use with --run-id)",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        help="Run ID (e.g. B12). Required if --shot is used.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output GEQDSK path. Default: data/<run>.geqdsk",
    )
    parser.add_argument(
        "--time-index",
        type=int,
        default=0,
        help="Time index in CDF (default: 0)",
    )
    parser.add_argument(
        "--base-path",
        type=str,
        default="/p/transparch/result/NSTX",
        help="TRANSP archive base path",
    )
    args = parser.parse_args()

    if args.run:
        shot_number, run_id = parse_run(args.run)
    else:
        if args.run_id is None:
            parser.error("--run-id is required when using --shot")
        shot_number = args.shot
        run_id = args.run_id

    file_info = search_transp_archive(
        shot_number,
        run_id=run_id,
        base_path=args.base_path,
        verbosity=0,
    )
    selected = select_run(file_info, run_id)
    if not selected:
        print(f"Error: No run found for shot {shot_number} run {run_id}", file=sys.stderr)
        return 1

    run_info = file_info[selected]
    cdf_file = run_info.get("files", {}).get("CDF")
    if not cdf_file:
        print(f"Error: No CDF file for run {selected}", file=sys.stderr)
        return 1

    eq_data = extract_equilibrium_from_cdf(cdf_file, time_index=args.time_index)
    if eq_data.get("psirz") is None:
        print("Error: PSIRZ not found or empty in CDF", file=sys.stderr)
        return 1

    if args.output is None:
        args.output = _repo / "data" / f"{shot_number}{run_id}.geqdsk"
    args.output = Path(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    write_geqdsk_file(
        eq_data,
        args.output,
        shot_number=shot_number,
        time_value=eq_data.get("time"),
        case_id=["TRANSP", "GEQDSK", str(shot_number), f"T{int((eq_data.get('time') or 0) * 1000)}MS", "", ""],
    )
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
