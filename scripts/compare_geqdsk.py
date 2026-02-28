#!/usr/bin/env python3
"""
Compare two GEQDSK files and print a summary of differences.

Usage:
    python scripts/compare_geqdsk.py path/to/a.geqdsk path/to/b.geqdsk
    python scripts/compare_geqdsk.py data/generated.geqdsk data/nstxu_01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_repo = Path(__file__).resolve().parents[1]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

from transpai.visualizer import extract_equilibrium_from_geqdsk


def _fmt(v) -> str:
    if v is None:
        return "N/A"
    if hasattr(v, "shape"):
        return f"array{getattr(v, 'shape', ())}"
    return f"{v:.6g}" if isinstance(v, (int, float)) else str(v)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two GEQDSK files")
    parser.add_argument("file_a", type=Path, help="First GEQDSK file")
    parser.add_argument("file_b", type=Path, help="Second GEQDSK file")
    parser.add_argument(
        "--brief",
        action="store_true",
        help="Only show scalar fields, skip arrays",
    )
    args = parser.parse_args()

    for p in (args.file_a, args.file_b):
        if not p.exists():
            print(f"Error: {p} does not exist", file=sys.stderr)
            return 1

    eq_a = extract_equilibrium_from_geqdsk(args.file_a)
    eq_b = extract_equilibrium_from_geqdsk(args.file_b)

    scalar_keys = [
        "rmag", "zmag", "rcentr", "bcentr", "psimag", "psilim", "ip",
        "nr", "nz", "time", "time_index",
    ]
    array_keys = ["rgrid", "zgrid", "psirz", "fpol", "pres", "qpsi", "boundary_r", "boundary_z"]

    print("=" * 70)
    print(f"Comparison: {args.file_a.name} vs {args.file_b.name}")
    print("=" * 70)

    print("\n--- Scalar fields ---")
    for key in scalar_keys:
        va = eq_a.get(key)
        vb = eq_b.get(key)
        if va is None and vb is None:
            continue
        diff = ""
        if va is not None and vb is not None and isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            if vb != 0:
                pct = 100 * abs(va - vb) / abs(vb)
                diff = f"  (rel diff: {pct:.2f}%)"
            elif va != vb:
                diff = "  (abs diff)"
        print(f"  {key:12s}: {_fmt(va):>16s}  |  {_fmt(vb):>16s}{diff}")

    if not args.brief:
        print("\n--- Array shapes ---")
        for key in array_keys:
            va = eq_a.get(key)
            vb = eq_b.get(key)
            sa = getattr(va, "shape", None) if va is not None else None
            sb = getattr(vb, "shape", None) if vb is not None else None
            match = "OK" if sa == sb else "MISMATCH"
            print(f"  {key:12s}: {sa}  |  {sb}  [{match}]")

        print("\n--- Array statistics (min, max, mean) ---")
        for key in ["psirz", "fpol", "qpsi"]:
            va = eq_a.get(key)
            vb = eq_b.get(key)
            if va is not None and hasattr(va, "ravel"):
                arr = va.ravel()
                print(f"  {key} (A): min={arr.min():.4e} max={arr.max():.4e} mean={arr.mean():.4e}")
            if vb is not None and hasattr(vb, "ravel"):
                arr = vb.ravel()
                print(f"  {key} (B): min={arr.min():.4e} max={arr.max():.4e} mean={arr.mean():.4e}")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
