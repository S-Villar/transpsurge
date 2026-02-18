#!/usr/bin/env python3
"""Process batch runs with random sampling and category filtering.

By default processes Stefan Gerhart's runs, but allows:
- Random sampling of runs
- Filtering by shot IDs
- Filtering by categories (file types like CDF, PH.CDF, TR.DAT, proc/cxrs, etc.)
"""

import argparse
import json
import random
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from transpai.config import Config
from transpai.explorer import search_transp_archive
from transpai.interpreter import TranspInterpreter


def load_stefan_runs():
    """Load the hardcoded ~80 runs from Stefan Gerhart's paper.
    
    This is the curated list from analyze_transp_shot.ipynb (lines 31-112).
    Duplicates (F66 and E55) are removed.
    """
    # Hardcoded list from notebook, removing duplicates
    runs = [
        (142301, "H56"),
        (142301, "E77"),
        (121123, "K34"),
        (121123, "N22"),
        (142301, "B85"),
        (142301, "E72"),
        (121123, "R42"),
        (121123, "Q62"),
        (142301, "D46"),
        (142301, "Y93"),
        (121123, "J26"),
        (121123, "K96"),
        (142301, "V91"),
        (142301, "U76"),
        (121123, "Q03"),
        (121123, "Q52"),
        (142301, "E55"),  # First occurrence
        (142301, "B58"),
        (121123, "B90"),
        (121123, "D48"),
        (142301, "E34"),
        (142301, "H47"),
        (121123, "B12"),
        (121123, "K70"),
        (142301, "J82"),
        (142301, "J92"),
        (121123, "N93"),
        (121123, "N39"),
        (142301, "J86"),
        (142301, "M16"),
        (121123, "J93"),
        (121123, "K55"),
        (142301, "W93"),
        (142301, "W88"),
        (121123, "D06"),
        (121123, "R32"),
        (142301, "W84"),
        (142301, "C15"),
        (121123, "Q42"),
        (121123, "B96"),
        (142301, "E59"),
        (142301, "O46"),
        (121123, "Q16"),
        (121123, "D18"),
        (142301, "E81"),
        (142301, "E83"),
        (121123, "Q39"),
        (121123, "Q29"),
        (142301, "W29"),
        (142301, "V21"),
        (121123, "K51"),
        (121123, "J38"),
        (142301, "L89"),
        (142301, "L94"),
        (121123, "N80"),
        (121123, "N75"),
        (142301, "S94"),
        (142301, "S39"),
        (121123, "Q65"),
        (121123, "K15"),
        (142301, "R77"),
        (142301, "M08"),
        (121123, "Q72"),
        (121123, "Q83"),
        (142301, "F83"),
        (142301, "K79"),
        (142301, "B37"),
        (142301, "F66"),  # First occurrence
        (142301, "U84"),
        (142301, "U85"),
        (142301, "F62"),
        # (142301, "F66"),  # DUPLICATE REMOVED
        (142301, "Q91"),
        # (142301, "E55"),  # DUPLICATE REMOVED
        (142301, "M21"),
        (142301, "C50"),
        (142301, "M32"),
        (142301, "M42"),
        (142301, "M26"),
        (142301, "G89"),
    ]
    
    # Remove duplicates by converting to set and back
    seen = set()
    unique_runs = []
    for run in runs:
        if run not in seen:
            seen.add(run)
            unique_runs.append(run)
    
    return unique_runs


@contextmanager
def time_block(durations: dict[str, float], label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        durations[label] = time.perf_counter() - start


def filter_runs_by_categories(
    run_list: list[tuple[int, str]],
    categories: list[str],
    base_path: str = "/p/transparch/result/NSTX",
    verbosity: int = 0,
) -> list[tuple[int, str]]:
    """Filter runs based on available file categories.
    
    Categories can include:
    - 'CDF': Main CDF file
    - 'PH.CDF': Profile/Physics CDF file
    - 'TR.DAT': Time-resolved ASCII data
    - 'TR.MSG': Messages file
    - 'proc': Processed data (has PH.CDF or TR.DAT)
    - 'cxrs': Charge exchange recombination spectroscopy (if available)
    - 'gscurated': Good GS error (filtered by GS error threshold)
    
    Args:
        run_list: List of (shot, run_id) tuples
        categories: List of category strings to filter by
        base_path: Base path to TRANSP archive
        verbosity: Verbosity level
        
    Returns:
        Filtered list of (shot, run_id) tuples
    """
    if not categories:
        return run_list
    
    filtered = []
    
    for shot, run_id in run_list:
        try:
            file_info = search_transp_archive(
                shot,
                run_id=run_id,
                base_path=base_path,
                verbosity=verbosity - 1 if verbosity > 0 else 0,
            )
            
            if not file_info:
                continue
            
            # Get the run info
            run_info = file_info.get(run_id.upper())
            if not run_info:
                # Try case-insensitive match
                for key in file_info.keys():
                    if key.upper() == run_id.upper():
                        run_info = file_info[key]
                        break
            
            if not run_info:
                continue
            
            files = run_info.get("files", {})
            
            # Check categories
            has_all = True
            for category in categories:
                category_upper = category.upper()
                
                if category_upper == "CDF":
                    if "CDF" not in files:
                        has_all = False
                        break
                elif category_upper == "PH.CDF":
                    if "PH.CDF" not in files:
                        has_all = False
                        break
                elif category_upper == "TR.DAT":
                    if "TR.DAT" not in files:
                        has_all = False
                        break
                elif category_upper == "TR.MSG":
                    if "TR.MSG" not in files:
                        has_all = False
                        break
                elif category_upper == "PROC":
                    # Processed data: has PH.CDF or TR.DAT
                    if "PH.CDF" not in files and "TR.DAT" not in files:
                        has_all = False
                        break
                elif category_upper == "CXRS":
                    # CXRS data: check for specific files (this is a placeholder)
                    # You may need to adjust based on actual CXRS file naming
                    if "PH.CDF" not in files:  # Often CXRS data is in PH.CDF
                        has_all = False
                        break
                elif category_upper == "GSCURATED":
                    # Good GS error: this would be filtered later by filter_gserror
                    # For now, just check if CDF exists
                    if "CDF" not in files:
                        has_all = False
                        break
            
            if has_all:
                filtered.append((shot, run_id))
                
        except Exception as e:
            if verbosity > 1:
                print(f"Warning: Error checking {shot}{run_id}: {e}")
            continue
    
    return filtered


def create_ip_vs_vars_plots(
    report_csv: Path,
    plots_dir: Path,
    base_name: str,
    *,
    max_plots_per_fig: int = 12,
) -> list[Path]:
    """Create multi-panel plots of Ip vs each variable in the report."""
    import math

    import matplotlib.pyplot as plt
    import csv

    if not report_csv.exists():
        return []

    with report_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if not rows:
            return []

    columns = reader.fieldnames or []
    # Use ip as x-axis if available; otherwise use shot or run index
    x_col = "ip" if "ip" in columns else "shot" if "shot" in columns else None
    if x_col is None:
        return []

    def parse_float(value: str | None) -> float | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            return None
        try:
            return float(value)
        except ValueError:
            return None

    numeric_data: dict[str, list[float | None]] = {col: [] for col in columns}
    for row in rows:
        for col in columns:
            numeric_data[col].append(parse_float(row.get(col)))

    x_vals_all = numeric_data[x_col]
    candidate_cols = [
        col
        for col in columns
        if col != x_col and any(val is not None for val in numeric_data[col])
    ]

    if not candidate_cols:
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []

    x_label = "Ip (A)" if x_col == "ip" else x_col.replace("_", " ").title()

    for idx in range(0, len(candidate_cols), max_plots_per_fig):
        cols_chunk = candidate_cols[idx : idx + max_plots_per_fig]
        ncols = 4
        nrows = int(math.ceil(len(cols_chunk) / ncols))
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4 * ncols, 3 * nrows))
        axes = axes.flatten()

        for ax, col in zip(axes, cols_chunk):
            y = numeric_data[col]
            x_vals = []
            y_vals = []
            for x, y_val in zip(x_vals_all, y):
                if x is not None and y_val is not None:
                    x_vals.append(x)
                    y_vals.append(y_val)
            ax.scatter(x_vals, y_vals, s=18, alpha=0.75)
            ax.set_xlabel(x_label)
            ax.set_ylabel(col)
            ax.grid(True, alpha=0.3)

        # Hide any unused axes
        for ax in axes[len(cols_chunk) :]:
            ax.axis("off")

        fig.tight_layout()
        part_idx = idx // max_plots_per_fig + 1
        suffix = f"_part{part_idx}" if len(candidate_cols) > max_plots_per_fig else ""
        output_path = plots_dir / f"{base_name}_ip_vs_vars{suffix}.png"
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def summarize_missing_columns(report_csv: Path) -> tuple[list[str], list[str]]:
    """Return (all_missing, any_missing) columns using only stdlib."""
    import csv

    if not report_csv.exists():
        return [], []

    with report_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        if not rows:
            return [], []

    columns = reader.fieldnames or []
    if not columns:
        return [], []

    def is_missing(value: str | None) -> bool:
        if value is None:
            return True
        return not value.strip()

    any_missing = []
    all_missing = []
    for col in columns:
        values = [row.get(col) for row in rows]
        missing_flags = [is_missing(v) for v in values]
        if any(missing_flags):
            any_missing.append(col)
        if all(missing_flags):
            all_missing.append(col)

    return all_missing, any_missing


def filter_runs_by_shots(
    run_list: list[tuple[int, str]],
    shot_ids: list[int] | None,
) -> list[tuple[int, str]]:
    """Filter runs by shot IDs.
    
    Args:
        run_list: List of (shot, run_id) tuples
        shot_ids: List of shot IDs to include (None means all)
        
    Returns:
        Filtered list of (shot, run_id) tuples
    """
    if shot_ids is None:
        return run_list
    
    shot_set = set(shot_ids)
    return [(shot, run_id) for shot, run_id in run_list if shot in shot_set]


def sample_random_runs(
    run_list: list[tuple[int, str]],
    n: int,
    seed: int | None = None,
) -> list[tuple[int, str]]:
    """Randomly sample n runs from the list.
    
    Args:
        run_list: List of (shot, run_id) tuples
        n: Number of runs to sample
        seed: Random seed for reproducibility
        
    Returns:
        Randomly sampled list of (shot, run_id) tuples
    """
    if seed is not None:
        random.seed(seed)
    
    if n >= len(run_list):
        return run_list
    
    return random.sample(run_list, n)


def main():
    """Main function to process runs with various filtering options."""
    parser = argparse.ArgumentParser(
        description="Process TRANSP runs with random sampling and category filtering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Default: process all Stefan's runs
  python scripts/process_batch_runs.py
  
  # Random sample of 4 runs with default categories
  python scripts/process_batch_runs.py --random 4
  
  # Random sample of 4 runs from specific shots with proc/cxrs categories
  python scripts/process_batch_runs.py --random 4 --shots 133964 135129 --categories proc cxrs
  
  # Process 40 runs with gscurated category
  python scripts/process_batch_runs.py --n-runs 40 --categories gscurated
        """
    )
    
    parser.add_argument(
        "--n-runs",
        type=int,
        default=None,
        help="Number of runs to process (default: all runs)",
    )
    parser.add_argument(
        "--random",
        type=int,
        default=None,
        metavar="N",
        help="Randomly sample N runs instead of taking first N",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--shots",
        type=int,
        nargs="+",
        default=None,
        help="Filter by specific shot IDs (e.g., --shots 133964 135129)",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["CDF"],  # Default: just require CDF file
        help="Filter by file categories: CDF, PH.CDF, TR.DAT, TR.MSG, proc, cxrs, gscurated (default: CDF)",
    )
    parser.add_argument(
        "--base-name",
        default="equilibria_batch",
        help="Base name for output files (default: equilibria_batch)",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts/plots_listshot",
        help="Directory for artifacts (default: artifacts/plots_listshot)",
    )
    parser.add_argument(
        "--no-timestamp",
        action="store_true",
        help="Do not append timestamp to output folder (reuse same folder, overwrite previous run)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second for animation (default: 10)",
    )
    parser.add_argument(
        "--bitrate",
        type=int,
        default=5000,
        help="Bitrate for MP4 (default: 5000)",
    )
    parser.add_argument(
        "--no-gif",
        action="store_false",
        dest="save_gif",
        help="Disable GIF output",
    )
    parser.set_defaults(save_gif=True)
    parser.add_argument(
        "--save-hdf5",
        action="store_true",
        help="Save batch outputs to an HDF5 file.",
    )
    parser.add_argument(
        "--hdf5-path",
        default=None,
        help="Optional output path for HDF5.",
    )
    parser.add_argument(
        "--no-filter-gserror",
        action="store_false",
        dest="filter_gserror",
        help="Disable GSERROR filtering (include runs with GSERROR == -1). By default, runs with GSERROR == -1 are filtered out.",
    )
    parser.set_defaults(filter_gserror=True)  # Default: filter GSERROR == -1
    parser.add_argument(
        "--ne-scale-factor",
        type=float,
        default=1.0,
        help="Multiply density (ne) by this factor before plotting (default: 1.0). Use 1e6 to convert from 10^14 m^-3 to m^-3.",
    )

    args = parser.parse_args()

    durations: dict[str, float] = {}
    total_start = time.perf_counter()

    # Load config
    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "config" / "example_config.yaml"
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    with time_block(durations, "load_config"):
        config = Config.from_file(config_path)
        interpreter = TranspInterpreter(config)
    
    # Load Stefan's runs
    print("=" * 80)
    print("Loading Stefan Gerhart's runs")
    print("=" * 80)
    with time_block(durations, "load_runs"):
        all_runs = load_stefan_runs()
    print(f"Loaded {len(all_runs)} total runs from Stefan's paper")
    
    # Filter by shot IDs if specified
    if args.shots:
        with time_block(durations, "filter_shots"):
            all_runs = filter_runs_by_shots(all_runs, args.shots)
        print(f"After filtering by shots {args.shots}: {len(all_runs)} runs")
    
    # Filter by categories
    if args.categories:
        print(f"\nFiltering by categories: {args.categories}")
        with time_block(durations, "filter_categories"):
            all_runs = filter_runs_by_categories(
                all_runs,
                args.categories,
                base_path=config.base_path,
                verbosity=config.verbosity,
            )
        print(f"After category filtering: {len(all_runs)} runs")
    
    if not all_runs:
        print("Error: No runs match the specified criteria!")
        sys.exit(1)
    
    # Sample runs
    if args.random:
        print(f"\nRandomly sampling {args.random} runs")
        if args.seed is not None:
            print(f"Using random seed: {args.seed}")
        with time_block(durations, "sample_runs"):
            selected_runs = sample_random_runs(all_runs, args.random, seed=args.seed)
    elif args.n_runs:
        print(f"\nTaking first {args.n_runs} runs")
        with time_block(durations, "sample_runs"):
            selected_runs = all_runs[:args.n_runs]
    else:
        print(f"\nProcessing all {len(all_runs)} runs")
        selected_runs = all_runs
    
    print(f"\nSelected {len(selected_runs)} runs to process:")
    for i, (shot, run_id) in enumerate(selected_runs[:10], 1):
        print(f"  {i}. {shot}{run_id}")
    if len(selected_runs) > 10:
        print(f"  ... and {len(selected_runs) - 10} more")
    
    # Process runs
    print("\n" + "=" * 80)
    print("Processing runs")
    print("=" * 80)
    
    # First run batch to see what gets skipped
    print(f"\nGSERROR filtering: {'ENABLED' if args.filter_gserror else 'DISABLED'}")
    if args.filter_gserror:
        print("  (Runs with GSERROR == -1 will be skipped)")
    
    with time_block(durations, "run_batch"):
        batch = interpreter.run_batch(
            selected_runs,
            time_index=None,
            filter_gserror=args.filter_gserror,
        )
    
    print(f"\nBatch processing summary:")
    print(f"  Included: {len(batch['eq_data_list'])}")
    print(f"  Skipped: {len(batch['skipped'])}")
    print(f"  Errors: {len(batch['errors'])}")
    
    # Count GSERROR skips separately
    gserror_skips = [s for s in batch["skipped"] if "GSERROR -1" in s]
    if gserror_skips:
        print(f"  Skipped due to GSERROR == -1: {len(gserror_skips)}")
    
    if batch["skipped"]:
        print("\nSkipped runs (showing first 20):")
        for skip in batch["skipped"][:20]:
            print(f"  {skip}")
    
    if batch["errors"]:
        print("\nErrors (showing first 10):")
        for err in batch["errors"][:10]:
            print(f"  {err}")
    
    if not batch["eq_data_list"]:
        print("\nERROR: No runs were successfully processed!")
        print("All runs were either skipped or had errors.")
        sys.exit(1)
    
    # Now save artifacts
    eq_data_list = batch["eq_data_list"]
    labels = [f"{eq['shot']}{eq['run_id']}" for eq in eq_data_list]
    
    if not eq_data_list:
        print("\nERROR: No runs were successfully processed!")
        print("All runs were either skipped or had errors.")
        sys.exit(1)
    
    print(f"\nSaving artifacts for {len(eq_data_list)} successful runs...")
    
    # Create new folder structure per run:
    # artifacts/plots_listshot/{base_name}/{timestamp}/viz/{plots, video}/
    # artifacts/plots_listshot/{base_name}/{timestamp}/out/
    run_suffix = datetime.now().strftime("%Y%m%d_%H%M%S") if not args.no_timestamp else ""
    base_folder = Path(args.artifacts_dir) / args.base_name
    sim_folder = base_folder / run_suffix if run_suffix else base_folder
    viz_dir = sim_folder / "viz"
    plots_dir = viz_dir / "plots"
    video_dir = viz_dir / "video"
    out_dir = sim_folder / "out"
    
    # Create all directories
    plots_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Save artifacts using the batch results directly
    from transpai.visualizer import (
        save_equilibrium_panel_animation,
        save_profiles_panel_animation,
    )
    
    batch_dir = sim_folder  # Keep for backward compatibility
    
    # Save runs metadata (dataset) to out/
    import csv
    runs_payload = {
        "runs": [(eq.get("shot"), eq.get("run_id")) for eq in eq_data_list],
        "skipped": batch["skipped"],
        "errors": batch["errors"],
    }
    with time_block(durations, "save_dataset"):
        (out_dir / "dataset.json").write_text(json.dumps(runs_payload, indent=2))
        with (out_dir / "dataset.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["shot", "run_id"])
            for eq in eq_data_list:
                writer.writerow([eq.get("shot"), eq.get("run_id")])
    
    # Save reports to out/
    report_paths = {}
    if True:  # Always save report
        with time_block(durations, "save_report"):
            report_paths = interpreter.save_batch_report(
                eq_data_list,
                artifacts_dir=str(out_dir),
                base_name="",  # Empty base_name so files are just "report.csv/json"
                formats=("csv", "json"),
            )

    # Save HDF5 output (multi-run dataset)
    hdf5_path = None
    if args.save_hdf5:
        with time_block(durations, "save_hdf5"):
            target = args.hdf5_path or str(out_dir / "transp_runs.h5")
            hdf5_path = interpreter.save_batch_hdf5(eq_data_list, output_path=target)
    
    # Create Ip vs variables plots from report
    ip_plot_paths: list[Path] = []
    all_missing_cols: list[str] = []
    any_missing_cols: list[str] = []
    report_csv = report_paths.get("csv") if report_paths else None
    if report_csv:
        with time_block(durations, "plot_ip_vs_vars"):
            ip_plot_paths = create_ip_vs_vars_plots(report_csv, plots_dir, args.base_name)
        all_missing_cols, any_missing_cols = summarize_missing_columns(report_csv)

    # Save panel animation using save_equilibrium_panel_animation
    # This uses plot_equilibrium_matplotlib internally with correct marker styles
    panel_path = None
    gif_path = None
    
    try:
        with time_block(durations, "save_panel_animation"):
            panel_path = save_equilibrium_panel_animation(
                eq_data_list,
                labels,
                video_dir / f"{args.base_name}_panel.mp4",
                fps=args.fps,
                bitrate=args.bitrate,
                frame_hold=1.5,
                save_gif=args.save_gif,  # Create GIF if requested
                frames_dir=plots_dir / f"{args.base_name}_panel_frames",  # Save frames to plots/
                ne_scale_factor=args.ne_scale_factor,
            )
        print(f"✓ Panel MP4 animation saved: {panel_path}")
        if args.save_gif:
            gif_path = panel_path.with_suffix(".gif")
            if gif_path.exists():
                print(f"✓ Panel GIF animation saved: {gif_path}")
    except RuntimeError as e:
        if "ffmpeg not found" in str(e):
            print(f"⚠ Warning: Could not create MP4 animation: {e}")
            print("  (ffmpeg not available - creating GIF from frames instead)")
            # Fallback: create frames and GIF manually
            from transpai.visualizer import plot_equilibrium_matplotlib, _save_gif_from_frames
            import matplotlib.pyplot as plt
            
            frames_dir = plots_dir / f"{args.base_name}_panel_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"Creating {len(eq_data_list)} frame images...")
            frame_paths = []
            for idx, eq_data in enumerate(eq_data_list):
                fig = plot_equilibrium_matplotlib(
                    eq_data,
                    show_time_annotation=False,
                    ne_scale_factor=args.ne_scale_factor,
                )
                frame_path = frames_dir / f"frame_{idx:04d}.png"
                fig.savefig(frame_path, dpi=120, bbox_inches="tight")
                plt.close(fig)
                frame_paths.append(frame_path)
                if (idx + 1) % 10 == 0:
                    print(f"  Created {idx + 1}/{len(eq_data_list)} frames...")
            
            print(f"✓ Created {len(frame_paths)} frames")
            
            # Create GIF from frames
            if args.save_gif and frame_paths:
                try:
                    gif_path = video_dir / f"{args.base_name}_panel.gif"
                    repeat_count = max(1, int(round(1.5 * args.fps)))  # frame_hold equivalent
                    _save_gif_from_frames(frame_paths, gif_path, fps=args.fps, repeat_count=repeat_count)
                    print(f"✓ Panel GIF animation saved: {gif_path}")
                except Exception as gif_err:
                    print(f"⚠ Warning: Could not create GIF: {gif_err}")
        else:
            raise
    except Exception as e:
        print(f"⚠ Warning: Could not create panel animation: {e}")
    
    results = {
        "panel_animation": panel_path,
        "report": report_paths,
        "ip_plots": ip_plot_paths,
        "hdf5": hdf5_path,
        "errors": batch["errors"],
        "skipped": batch["skipped"],
        "missing_all": all_missing_cols,
        "missing_any": any_missing_cols,
    }
    
    print("\n" + "=" * 80)
    print("Processing complete!")
    print("=" * 80)
    print(f"\nArtifact structure:")
    print(f"  Simulation folder: {sim_folder}")
    print(f"  ├── viz/")
    print(f"  │   ├── plots/")
    print(f"  │   └── video/")
    print(f"  └── out/")
    print(f"      ├── dataset.csv/json (list of equilibria)")
    print(f"      ├── report.csv/json (scalar parameters)")
    print(f"      └── transp_runs.h5 (multi-run profiles/geometry)")
    print(f"\nPanel animation: {results.get('panel_animation')}")
    if results.get("panel_animation"):
        gif_path = results["panel_animation"].with_suffix(".gif")
        if gif_path.exists():
            print(f"GIF animation: {gif_path}")
    if results.get("report"):
        print(f"\nReports saved to: {out_dir}")
        for fmt, path in results["report"].items():
            print(f"  {fmt.upper()}: {path}")
    if results.get("hdf5"):
        print(f"\nHDF5 saved to: {results['hdf5']}")
    if results.get("ip_plots"):
        print("\nIp vs variables plots:")
        for plot_path in results["ip_plots"]:
            print(f"  {plot_path}")
    if results.get("missing_all"):
        print("\nReport columns with all values missing:")
        print(f"  {', '.join(results['missing_all'])}")
    if results.get("missing_any"):
        print("\nReport columns with any values missing:")
        print(f"  {', '.join(results['missing_any'])}")
    if results.get("errors"):
        print(f"\nErrors encountered: {len(results['errors'])}")
        for err in results["errors"][:10]:  # Show first 10 errors
            print(f"  {err}")

    total_time = time.perf_counter() - total_start
    durations["total"] = total_time
    print("\nProfiling report (seconds):")
    for label, seconds in sorted(durations.items(), key=lambda item: item[1], reverse=True):
        print(f"  {label}: {seconds:.2f}")


if __name__ == "__main__":
    main()
