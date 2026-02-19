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

    for idx, eq_data in enumerate(eq_list):
        label = f"{eq_data['shot']}{eq_data['run_id']}"
        fig = plot_equilibrium_matplotlib(
            eq_data,
            show_time_annotation=False,
            show_xpoint_zoom=True,
            zoom_contour_spline=args.zoom_contour_spline,
        )
        out_path = out_dir / f"{label}_panel{args.suffix}.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        if (idx + 1) % 10 == 0:
            print(f"  Saved {idx + 1}/{len(eq_list)}...")

    print(f"\nPanels saved to: {out_dir}")


if __name__ == "__main__":
    main()
