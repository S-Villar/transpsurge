#!/usr/bin/env python3
"""
List variables in TRANSP CDF relevant for Ip via j_φ integration.
"""

from __future__ import annotations

import sys
from pathlib import Path

_repo = Path(__file__).resolve().parents[1]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

from transpai.explorer import search_transp_archive, select_run


def main() -> int:
    shot_number = 121123
    run_id = "B12"
    base_path = "/p/transparch/result/NSTX"

    file_info = search_transp_archive(
        shot_number,
        run_id=run_id,
        base_path=base_path,
        verbosity=1,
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

    print(f"\nOpening CDF: {cdf_file}\n")

    import netCDF4
    nc = netCDF4.Dataset(cdf_file, "r")
    all_vars = list(nc.variables.keys())

    # Exact names to look for
    exact_names = [
        "FFPRIME", "PPRIME", "FFPRIM", "PPRIM", "PLCUR", "JTOR", "j_phi",
        "current density", "GFUNC", "FBX", "PPLAS", "Q", "PSIRZ", "RGRID", "ZGRID",
    ]

    # Substring patterns for broader search
    patterns = ["FFPR", "PPRI", "PLCUR", "JTOR", "CUR"]

    print("=" * 70)
    print("1. EXACT MATCHES (from predefined list)")
    print("=" * 70)
    found_exact = []
    for name in exact_names:
        if name in all_vars:
            found_exact.append(name)
    for name in sorted(found_exact):
        v = nc.variables[name]
        dims = v.dimensions
        shape = v.shape
        print(f"  {name}: shape={shape}, dimensions={dims}")
    if not found_exact:
        print("  (none found)")

    print("\n" + "=" * 70)
    print("2. VARIABLES CONTAINING: FFPR, PPRI, PLCUR, JTOR, CUR")
    print("=" * 70)
    found_pattern = set()
    for var_name in all_vars:
        upper = var_name.upper()
        for pat in patterns:
            if pat.upper() in upper:
                found_pattern.add(var_name)
                break
    for name in sorted(found_pattern):
        v = nc.variables[name]
        dims = v.dimensions
        shape = v.shape
        print(f"  {name}: shape={shape}, dimensions={dims}")
    if not found_pattern:
        print("  (none found)")

    print("\n" + "=" * 70)
    print("3. ALL VARIABLES (for reference)")
    print("=" * 70)
    for name in sorted(all_vars):
        v = nc.variables[name]
        dims = v.dimensions
        shape = v.shape
        print(f"  {name}: shape={shape}, dimensions={dims}")

    nc.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
