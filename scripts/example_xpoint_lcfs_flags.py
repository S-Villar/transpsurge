#!/usr/bin/env python3
"""
Example: toggle xpoint_method and lcfs_method flags and compare results.

Usage:
  python scripts/example_xpoint_lcfs_flags.py [--visualize]
  python scripts/example_xpoint_lcfs_flags.py --config config/example_config.yaml --shot 121123 --run B12
  python scripts/example_xpoint_lcfs_flags.py --shot 121123 --run B12 --diagnostic

  --diagnostic: run both methods and print X-point/LCFS difference metrics
"""

import argparse
import sys
from pathlib import Path

_repo = Path(__file__).resolve().parents[1]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

import numpy as np
from transpai.config import Config
from transpai.visualizer import (
    postprocess_equilibrium,
    plot_equilibrium_matplotlib,
    extract_equilibrium_from_cdf,
    print_xpoint_lcfs_diagnostic,
)
from transpai.explorer import search_transp_archive, select_run


def _synthetic_diverted_eq():
    """Create synthetic psi with known saddle for demo."""
    rgrid = np.linspace(0.3, 1.0, 65)
    zgrid = np.linspace(-0.4, 0.4, 65)
    RR, ZZ = np.meshgrid(rgrid, zgrid)
    axis_r, axis_z = 0.5, 0.0
    xpt_r, xpt_z = 0.6, 0.05
    well = (RR - axis_r) ** 2 + (ZZ - axis_z) ** 2
    saddle_term = (RR - xpt_r) ** 2 - (ZZ - xpt_z) ** 2
    psirz = -1.0 + well - 1.5 * saddle_term
    return {
        "psirz": psirz,
        "rgrid": rgrid,
        "zgrid": zgrid,
        "rmag": axis_r,
        "zmag": axis_z,
    }


def _min_dist_lcfs_to_xpoints(post):
    lr, lz = post.get("lcfs_r"), post.get("lcfs_z")
    xpts = post.get("xpoints", [])
    if lr is None or lz is None or not xpts:
        return None
    d = float("inf")
    for xp in xpts:
        rx, zx = xp["r"], xp["z"]
        dists = np.sqrt((np.asarray(lr) - rx) ** 2 + (np.asarray(lz) - zx) ** 2)
        d = min(d, float(np.min(dists)))
    return d


def main():
    parser = argparse.ArgumentParser(
        description="Run X-point/LCFS methods with legacy vs subgrid_quadratic/levelset_projected"
    )
    parser.add_argument("--config", default="config/example_config.yaml", help="Config file path")
    parser.add_argument("--shot", type=int, help="Override shot number (uses CDF if available)")
    parser.add_argument("--run", dest="run_id", help="Override run id (e.g. B12)")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic psi instead of CDF")
    parser.add_argument("--visualize", action="store_true", help="Show matplotlib plot")
    parser.add_argument("--save", type=str, help="Save plot to path")
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Run both methods and print X-point/LCFS difference metrics",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = _repo / config_path
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        sys.exit(1)

    config = Config.from_file(config_path)
    if args.shot:
        config = config.with_overrides(shot_number=args.shot, run_id=args.run_id)

    eq_data = None
    if args.synthetic:
        eq_data = _synthetic_diverted_eq()
        print("Using synthetic diverted equilibrium")
    elif args.shot:
        try:
            file_info = search_transp_archive(
                config.shot_number,
                run_id=config.run_id,
                base_path=config.base_path,
            )
            selected = select_run(file_info, config.run_id)
            if not selected:
                print(f"No run found for shot {config.shot_number} run {config.run_id}")
                sys.exit(1)
            cdf_file = file_info[selected].get("files", {}).get("CDF")
            if not cdf_file:
                print("No CDF file found")
                sys.exit(1)
            eq_data = extract_equilibrium_from_cdf(cdf_file, config.time_index)
            eq_data["rmag"] = eq_data.get("rmag")
            eq_data["zmag"] = eq_data.get("zmag")
            print(f"Loaded CDF: shot {config.shot_number} run {selected}")
        except Exception as e:
            print(f"Failed to load CDF: {e}")
            print("Falling back to synthetic data")
            eq_data = _synthetic_diverted_eq()
    else:
        eq_data = _synthetic_diverted_eq()
        print("No --shot specified; using synthetic data")

    if eq_data.get("psirz") is None:
        print("No PSIRZ data available")
        sys.exit(1)

    print()
    print("=" * 60)
    print("Method comparison: legacy vs subgrid_quadratic + levelset_projected")
    print("=" * 60)

    post_legacy = postprocess_equilibrium(eq_data, xpoint_method="legacy", lcfs_method="legacy")
    post_new = postprocess_equilibrium(
        eq_data,
        xpoint_method="subgrid_quadratic",
        lcfs_method="levelset_projected",
    )

    print("\nLegacy:")
    print(f"  X-points: {len(post_legacy.get('xpoints', []))}")
    for i, xp in enumerate(post_legacy.get("xpoints", [])):
        print(f"    [{i}] R={xp.get('r'):.4f} Z={xp.get('z'):.4f} psi={xp.get('psi'):.6f}")
    print(f"  LCFS source: {post_legacy.get('lcfs_source', 'N/A')}")
    d_leg = _min_dist_lcfs_to_xpoints(post_legacy)
    print(f"  Min LCFS–X-point distance: {d_leg:.6f} m" if d_leg is not None else "  (N/A)")

    print("\nSubgrid + levelset_projected:")
    print(f"  X-points: {len(post_new.get('xpoints', []))}")
    for i, xp in enumerate(post_new.get("xpoints", [])):
        print(f"    [{i}] R={xp.get('r'):.4f} Z={xp.get('z'):.4f} psi={xp.get('psi'):.6f} grad={xp.get('grad', 0):.2e}")
    print(f"  LCFS source: {post_new.get('lcfs_source', 'N/A')}")
    d_new = _min_dist_lcfs_to_xpoints(post_new)
    print(f"  Min LCFS–X-point distance: {d_new:.6f} m" if d_new is not None else "  (N/A)")

    if d_leg is not None and d_new is not None:
        print(f"\n  Improvement: {d_leg - d_new:.6f} m" if d_new <= d_leg else f"\n  (Legacy closer in this case)")

    if args.diagnostic:
        print_xpoint_lcfs_diagnostic(eq_data, post_legacy, post_new)

    if args.visualize or args.save:
        eq_data["postprocess"] = post_new
        fig = plot_equilibrium_matplotlib(eq_data, show_xpoint_zoom=True)
        if args.save:
            fig.savefig(args.save, dpi=120, bbox_inches="tight")
            print(f"\nSaved plot to {args.save}")
        if args.visualize:
            import matplotlib.pyplot as plt
            plt.show()
        else:
            import matplotlib.pyplot as plt
            plt.close(fig)


if __name__ == "__main__":
    main()
