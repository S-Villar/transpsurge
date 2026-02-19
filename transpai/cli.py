"""Command-line interface for transpai."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import Config
from .interpreter import TranspInterpreter
from .visualizer import postprocess_equilibrium, print_xpoint_lcfs_diagnostic, show_visualization


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run TRANSP interpreter workflow.")
    parser.add_argument(
        "--config",
        default="config/example_config.yaml",
        help="Path to YAML/JSON config file.",
    )
    parser.add_argument("--shot", type=int, help="Override shot number.")
    parser.add_argument("--run", dest="run_id", help="Override run id (e.g. H56).")
    parser.add_argument("--time-index", type=int, help="Override time index.")
    parser.add_argument("--verbosity", type=int, choices=[0, 1, 2], help="Verbosity level.")
    parser.add_argument(
        "--backend",
        choices=["auto", "matplotlib", "holoviews"],
        default="auto",
        help="Visualization backend.",
    )
    parser.add_argument(
        "--batch-first10",
        action="store_true",
        help="Run batch animation for the first 10 runs.",
    )
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Save animation artifacts to the artifacts directory.",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Directory to write artifacts into.",
    )
    parser.add_argument("--fps", type=int, default=6, help="Frames per second for animation.")
    parser.add_argument(
        "--bitrate",
        type=int,
        default=5000,
        help="Bitrate (kbps) for MP4 animation output.",
    )
    parser.add_argument(
        "--no-gif",
        action="store_false",
        dest="save_gif",
        help="Disable GIF output (enabled by default).",
    )
    parser.set_defaults(save_gif=True)
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Save Miller parameters/diverted classification report.",
    )
    parser.add_argument(
        "--report-formats",
        default="csv,json",
        help="Comma-separated report formats (csv,json).",
    )
    parser.add_argument(
        "--save-zarr",
        action="store_true",
        help="Save equilibrium data to a consolidated Zarr store.",
    )
    parser.add_argument(
        "--zarr-path",
        default=None,
        help="Optional path for the Zarr output.",
    )
    parser.add_argument(
        "--save-profiles",
        action="store_true",
        help="Save a profile-only MP4 animation.",
    )
    parser.add_argument(
        "--xpoint-method",
        choices=["legacy", "subgrid_quadratic"],
        default="legacy",
        help="X-point detection method (default: legacy).",
    )
    parser.add_argument(
        "--lcfs-method",
        choices=["legacy", "levelset_projected", "trace_from_xpoint"],
        default="legacy",
        help="LCFS extraction: legacy | levelset_projected | trace_from_xpoint (X-point-anchored tracing)",
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Run both legacy and subgrid methods, print X-point/LCFS difference metrics.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config_path = Path(args.config)
    config = Config.from_file(config_path)
    config = config.with_overrides(
        shot_number=args.shot,
        run_id=args.run_id,
        time_index=args.time_index,
        verbosity=args.verbosity,
        xpoint_method=args.xpoint_method,
        lcfs_method=args.lcfs_method,
    )

    interpreter = TranspInterpreter(config)
    if args.batch_first10:
        first10 = [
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
        ]
        if args.save_artifacts:
            formats = tuple(fmt.strip() for fmt in args.report_formats.split(",") if fmt.strip())
            results = interpreter.save_batch_artifacts(
                first10,
                artifacts_dir=args.artifacts_dir,
                base_name="equilibria_first10",
                fps=args.fps,
                bitrate=args.bitrate,
                save_gif=args.save_gif,
                save_report=args.save_report,
                report_formats=formats,
                save_profiles_animation=args.save_profiles,
                save_zarr=args.save_zarr,
                zarr_path=args.zarr_path,
            )
            print(f"Saved artifacts: {results['artifacts']}")
            if results.get("report"):
                print(f"Saved report: {results['report']}")
            if results["errors"]:
                print("Errors:")
                for err in results["errors"]:
                    print(f"  {err}")
        else:
            print("Batch selected but --save-artifacts not provided.")
        return

    results = interpreter.run(backend=args.backend)
    eq_data = results.get("eq_data", {})
    if args.diagnostic and eq_data.get("psirz") is not None:
        post_legacy = postprocess_equilibrium(eq_data, xpoint_method="legacy", lcfs_method="legacy")
        post_new = postprocess_equilibrium(
            eq_data,
            xpoint_method="subgrid_quadratic",
            lcfs_method="levelset_projected",
        )
        print_xpoint_lcfs_diagnostic(eq_data, post_legacy, post_new)
    show_visualization(results["visualization"])


if __name__ == "__main__":
    main()
