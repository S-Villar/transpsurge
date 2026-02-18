#!/usr/bin/env python3
"""Diagnostic: run batch equilibria and report LCFS source summary."""

import argparse
import sys
from pathlib import Path

# Ensure repo root is on path for imports
_repo = Path(__file__).resolve().parents[1]
if str(_repo) not in sys.path:
    sys.path.insert(0, str(_repo))

from transpai.config import Config
from transpai.interpreter import TranspInterpreter


def main():
    parser = argparse.ArgumentParser(
        description="Run batch equilibria and report LCFS source summary"
    )
    parser.add_argument(
        "-n",
        "--n-runs",
        type=int,
        default=20,
        help="Number of runs to process (default: 20)",
    )
    parser.add_argument(
        "--random",
        type=int,
        default=None,
        metavar="N",
        help="Randomly sample N runs instead of first N",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--no-filter-gserror",
        action="store_false",
        dest="filter_gserror",
        help="Include runs with GSERROR == -1",
    )
    parser.set_defaults(filter_gserror=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "config" / "example_config.yaml"
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    config = Config.from_file(config_path)
    interpreter = TranspInterpreter(config)

    from scripts.process_batch_runs import load_stefan_runs, sample_random_runs

    all_runs = load_stefan_runs()
    if args.random:
        selected = sample_random_runs(all_runs, args.random, seed=args.seed)
    else:
        selected = all_runs[: args.n_runs]

    print("=" * 70)
    print("Batch equilibria diagnostic")
    print("=" * 70)
    print(f"Processing {len(selected)} runs...")
    print()

    batch = interpreter.run_batch(
        selected,
        time_index=None,
        filter_gserror=args.filter_gserror,
    )

    eq_list = batch["eq_data_list"]
    if not eq_list:
        print("No equilibria processed.")
        sys.exit(1)

    sources: dict[str, int] = {}
    for eq in eq_list:
        post = eq.get("postprocess")
        src = post.get("lcfs_source", "unknown") if post else "none"
        sources[src] = sources.get(src, 0) + 1

    print("Results:")
    print(f"  Total processed: {len(eq_list)}")
    print("  LCFS sources:")
    for src, count in sorted(sources.items()):
        print(f"    {src}: {count}")


if __name__ == "__main__":
    main()
