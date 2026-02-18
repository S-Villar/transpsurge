#!/usr/bin/env python3
"""Print the Stefan Gerhart scenario list used by process_batch_runs."""

from __future__ import annotations

import ast
from pathlib import Path


def _extract_runs_from_source(source_path: Path) -> list[tuple[int, str]]:
    """Parse process_batch_runs.py and extract the runs list literal."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "load_stefan_runs":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for target in stmt.targets:
                        if isinstance(target, ast.Name) and target.id == "runs":
                            if isinstance(stmt.value, ast.List):
                                return ast.literal_eval(stmt.value)
    raise RuntimeError("Could not find runs list in load_stefan_runs().")


def _dedupe_runs(runs: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Preserve order while removing duplicates."""
    seen: set[tuple[int, str]] = set()
    unique_runs: list[tuple[int, str]] = []
    for run in runs:
        if run not in seen:
            seen.add(run)
            unique_runs.append(run)
    return unique_runs


def main() -> None:
    source_path = Path(__file__).resolve().parent / "process_batch_runs.py"
    runs = _extract_runs_from_source(source_path)
    runs = _dedupe_runs(runs)

    print("Stefan Gerhart runs used for TRANSP archive loading:")
    for idx, (shot, run_id) in enumerate(runs, start=1):
        print(f"{idx:3d}. {shot}{run_id} ({shot}, {run_id})")
    print(f"\nTotal runs: {len(runs)}")


if __name__ == "__main__":
    main()
