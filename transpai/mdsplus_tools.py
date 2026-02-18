#!/usr/bin/env python3
"""MDSplus helper utilities for crawling trees and shots."""

from __future__ import annotations

import os
import sys

# Try to import toksearch and MDSplus
try:
    from toksearch.signal.mds import MdsTreePath, MdsSignal
    print("✓ toksearch MDS classes imported")
except ImportError as e:
    print(f"ERROR: toksearch not properly installed: {e}")
    print("Make sure to:")
    print("  1. Load modules: module load anaconda3/2024.10-1-gcc-13.2.0-e5yec mdsplus/7.142.81")
    print("  2. Activate a conda/env with toksearch + MDSplus")
    print("     Example: source activate <your_env_name>")
    sys.exit(1)

try:
    import MDSplus
    print("✓ MDSplus imported")
except ImportError as e:
    print(f"ERROR: MDSplus not available: {e}")
    print("Load MDSplus module: module load mdsplus/7.142.81")
    sys.exit(1)


def crawl_tree_mdsplus(tree_name: str, server: str | None = None, shot_range: tuple[int, int] | None = None):
    """Crawl an MDSplus tree using native MDSplus and list all available shots."""
    print(f"\n{'='*80}")
    print(f"Crawling MDSplus tree: {tree_name}")
    if server:
        print(f"Server: {server}")
    print(f"{'='*80}\n")

    try:
        if server:
            os.environ["MDS_SERVER"] = server

        tree = MDSplus.Tree(tree_name, -1)
        print("Tree opened successfully")
        print(f"Tree name: {tree_name}")

        if shot_range:
            min_shot, max_shot = shot_range
            shots = range(min_shot, max_shot + 1)
            print(f"Checking shots in range: {min_shot} to {max_shot}")
        else:
            print("No shot range specified. You may need to specify shot_range parameter.")
            print("Example: crawl_tree_mdsplus('TRANSP_NSTX', shot_range=(100000, 200000))")
            return

        valid_shots = []
        for shot in shots:
            try:
                test_tree = MDSplus.Tree(tree_name, shot)
                valid_shots.append(shot)

                if len(valid_shots) <= 5:
                    print(f"\nShot {shot}:")
                    try:
                        test_tree.getNodeWild("***")
                        print("  Tree accessible")
                    except Exception:
                        print("  Tree accessible (node listing may be limited)")

                test_tree.close()

            except MDSplus.TreeNNF:
                pass
            except Exception as e:
                if len(valid_shots) < 10:
                    print(f"  Error accessing shot {shot}: {e}")
                continue

        print(f"\n{'='*80}")
        print(f"Summary for {tree_name}:")
        print(f"  Total shots checked: {len(shots)}")
        print(f"  Valid shots found: {len(valid_shots)}")
        if valid_shots:
            print(f"  Shot range: {min(valid_shots)} to {max(valid_shots)}")
            if len(valid_shots) <= 20:
                print(f"  Shots: {valid_shots}")
            else:
                print(f"  First 10 shots: {valid_shots[:10]}")
                print(f"  Last 10 shots: {valid_shots[-10:]}")
        print(f"{'='*80}\n")

        tree.close()
        return valid_shots

    except Exception as e:
        print(f"Error connecting to tree {tree_name}: {e}")
        import traceback
        traceback.print_exc()
        return []


def crawl_tree_toksearch(tree_name: str, server: str | None = None, path_pattern: str | None = None):
    """Crawl an MDSplus tree using toksearch's MdsTreePath."""
    print(f"\n{'='*80}")
    print(f"Crawling with toksearch: {tree_name}")
    if server:
        print(f"Server: {server}")
    if path_pattern:
        print(f"Path pattern: {path_pattern}")
    print(f"{'='*80}\n")

    try:
        if server:
            tree_path = MdsTreePath(tree=tree_name, server=server)
        else:
            tree_path = MdsTreePath(tree=tree_name)

        print(f"✓ MdsTreePath created for tree: {tree_name}")
        print(f"Tree path object: {tree_path}")

        print("\nNote: Use MdsTreePath to navigate tree structure")
        print("Example usage:")
        print(f"  tree_path = MdsTreePath(tree='{tree_name}')")
        print("  # Then use tree_path methods to explore the tree")

        return tree_path

    except Exception as e:
        print(f"Error with toksearch: {e}")
        import traceback
        traceback.print_exc()
        return None


def main() -> None:
    """Main function to crawl multiple trees."""
    print("=" * 80)
    print("MDSplus Tree Crawler")
    print("=" * 80)
    print("\nThis script crawls MDSplus trees to find available shots.")
    print("It can use both native MDSplus and toksearch methods.\n")

    trees = [
        {"name": "TRANSP_NSTX", "server": "TRANSPGRID.PPPL.GOV"},
        {"name": "TRANSP_NSTU", "server": "TRANSPGRID.PPPL.GOV"},
    ]

    shot_ranges = {
        "TRANSP_NSTX": (100000, 200000),
        "TRANSP_NSTU": (200000, 210000),
    }

    print("Available trees:")
    for tree in trees:
        print(f"  - {tree['name']} (Server: {tree['server']})")

    print("\nExample usage:")
    print("  # Crawl NSTX tree")
    print("  crawl_tree_mdsplus('TRANSP_NSTX', server='TRANSPGRID.PPPL.GOV', shot_range=(100000, 200000))")

    for tree in trees:
        tree_name = tree["name"]
        server = tree["server"]
        shot_range = shot_ranges.get(tree_name)

        print(f"\nCrawling {tree_name}...")
        crawl_tree_mdsplus(tree_name, server, shot_range)
