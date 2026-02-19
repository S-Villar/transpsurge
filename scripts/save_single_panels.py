#!/usr/bin/env python3
"""Save equilibrium panel PNGs for specific runs."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

_repo = Path(__file__).resolve().parents[1]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

from transpai.config import Config
from transpai.interpreter import TranspInterpreter
from transpai.visualizer import plot_equilibrium_matplotlib


def main():
    import argparse
    from scripts.process_batch_runs import load_stefan_runs

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=str, help="Single run to process (e.g. 121123B12)")
    parser.add_argument(
        "--xpoint-method",
        choices=["legacy", "subgrid_quadratic"],
        default="subgrid_quadratic",
        help="X-point detection method (default: subgrid_quadratic)",
    )
    parser.add_argument(
        "--lcfs-method",
        choices=["legacy", "levelset_projected", "trace_from_xpoint"],
        default="legacy",
        help="LCFS extraction: legacy | levelset_projected | trace_from_xpoint (X-point-anchored, fallback to levelset)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="",
        help="Suffix for output filenames (e.g. _new for panel_new.png)",
    )
    parser.add_argument(
        "--include-xpoint-vertices",
        action="store_true",
        help="Insert X-points as vertices in separatrix contours so they cross there",
    )
    parser.add_argument(
        "--zoom-contour-spline",
        action="store_true",
        help="Enable cubic spline smoothing for zoom contours (default: piecewise linear)",
    )
    parser.add_argument(
        "--lcfs-patch",
        action="store_true",
        help="Enable LCFS X-point patcher to regularize noisy core",
    )
    parser.add_argument(
        "--lcfs-patch-method",
        choices=["parametric_spline", "polyfit_axiswise", "gridded"],
        default="gridded",
        help="LCFS patch method (default: parametric_spline)",
    )
    parser.add_argument(
        "--show-branches",
        action="store_true",
        help="Show the 4 identified branches in zoom (cyan=N, lime=S, orange=E, magenta=W) and N/E/W/S labels",
    )
    parser.add_argument(
        "--lcfs-patch-r-in",
        type=float,
        default=2.0,
        help="LCFS patch annulus inner radius in cells (default: 2, points 2-7 from X-point)",
    )
    parser.add_argument(
        "--lcfs-patch-r-out",
        type=float,
        default=7.0,
        help="LCFS patch annulus outer radius in cells (default: 7)",
    )
    parser.add_argument(
        "--lcfs-patch-order",
        type=int,
        default=4,
        help="Polynomial order for gridded connector fit (default: 4)",
    )
    parser.add_argument(
        "--order-compare",
        action="store_true",
        help="Generate panels for orders 1,2,3,4 with suffixes _order1, _order2, etc.",
    )
    args = parser.parse_args()

    if args.run:
        shot = int(args.run[:6])
        run_id = args.run[6:]
        runs = [(shot, run_id)]
    else:
        runs = load_stefan_runs()
    config_path = _repo / "config" / "example_config.yaml"
    config = Config.from_file(config_path)
    config = config.with_overrides(
        xpoint_method=args.xpoint_method,
        lcfs_method=args.lcfs_method,
        include_xpoint_vertices=args.include_xpoint_vertices,
        lcfs_patch_enabled=args.lcfs_patch,
        lcfs_patch_method=args.lcfs_patch_method,
    )
    interpreter = TranspInterpreter(config)

    out_dir = _repo / "artifacts" / "plots_listshot" / "single_panels"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(runs)} runs...")
    batch = interpreter.run_batch(runs, time_index=None, filter_gserror=True)
    eq_list = batch["eq_data_list"]

    if not eq_list:
        print("No equilibria processed.")
        sys.exit(1)

    orders_to_run = [1, 2, 3, 4] if args.order_compare else [args.lcfs_patch_order]
    suffix_for_order = args.order_compare

    for idx, eq_data in enumerate(eq_list):
        label = f"{eq_data['shot']}{eq_data['run_id']}"
        for order in orders_to_run:
            fig = plot_equilibrium_matplotlib(
                eq_data,
                show_time_annotation=False,
                show_xpoint_zoom=True,
                zoom_contour_spline=args.zoom_contour_spline,
                lcfs_patch_in_zoom=args.lcfs_patch,
                lcfs_patch_show_branches=args.show_branches,
                lcfs_patch_method=args.lcfs_patch_method,
                lcfs_patch_r_in_cells=args.lcfs_patch_r_in,
                lcfs_patch_r_out_cells=args.lcfs_patch_r_out,
                lcfs_patch_poly_order=order,
            )
            order_suffix = f"_order{order}" if suffix_for_order else ""
            out_path = out_dir / f"{label}_panel{args.suffix}{order_suffix}.png"
            fig.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
        if (idx + 1) % 10 == 0:
            print(f"  Saved {idx + 1}/{len(eq_list)}...")

    print(f"\nPanels saved to: {out_dir}")


if __name__ == "__main__":
    main()
