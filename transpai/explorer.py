"""Archive exploration utilities for TRANSP runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def search_transp_archive(
    shot_number: int | str,
    run_id: str | None = None,
    base_path: str = "/p/transparch/result/NSTX",
    *,
    verbosity: int = 0,
) -> dict[str, dict[str, Any]]:
    """
    Search the TRANSP archive for a shot and optional run ID.

    Returns a dict keyed by run_id with file paths grouped by type.
    """
    shot_str = str(shot_number)
    base = Path(base_path)
    found_files: dict[str, dict[str, Any]] = {}

    if run_id:
        run_variants = {run_id, run_id.upper(), run_id.lower()}
        patterns = {f"{shot_str}{variant}*" for variant in run_variants if variant}
    else:
        patterns = {f"{shot_str}*"}

    for subdir in sorted(base.glob("[0-9][0-9]/")):
        files_set: dict[str, Path] = {}
        for pattern in patterns:
            for file_path in subdir.glob(pattern):
                files_set[str(file_path)] = file_path
        files = list(files_set.values())
        if not files:
            continue

        if verbosity >= 1:
            print(f"Found in {subdir.name}/")

        for f in files:
            name = f.stem
            if len(name) <= len(shot_str):
                continue

            run = name[len(shot_str) :]
            if run.endswith(("PH", "TR", "ex")):
                run = run[:-2]

            if run not in found_files:
                found_files[run] = {
                    "run_id": run,
                    "shot": int(shot_number),
                    "directory": str(subdir),
                    "files": {},
                }

            suffix = f.suffix.upper()
            if suffix == ".CDF":
                if "PH" in f.name:
                    found_files[run]["files"]["PH.CDF"] = str(f)
                else:
                    found_files[run]["files"]["CDF"] = str(f)
            elif suffix == ".DAT":
                found_files[run]["files"]["TR.DAT"] = str(f)
            elif suffix == ".MSG":
                found_files[run]["files"]["TR.MSG"] = str(f)
            elif suffix == ".INF":
                found_files[run]["files"]["INF"] = str(f)
            elif "FPPRF" in f.name:
                found_files[run]["files"]["FPPRF.DATA.gz"] = str(f)
            elif "nubeam_init" in f.name:
                found_files[run]["files"]["nubeam_init.dat"] = str(f)
            elif "ex.for" in f.name:
                found_files[run]["files"]["ex.for"] = str(f)
            else:
                found_files[run]["files"][f.name] = str(f)

    if verbosity >= 1:
        print(f"Found {len(found_files)} run(s) for shot {shot_number}")

    return found_files


def list_runs(file_info: dict[str, Any]) -> list[str]:
    """List run IDs available in the file_info mapping."""
    return sorted(file_info.keys())


def summarize_file_types(file_info: dict[str, Any]) -> dict[str, int]:
    """Summarize file types across all runs."""
    summary: dict[str, int] = {}
    for info in file_info.values():
        for key in info.get("files", {}).keys():
            summary[key] = summary.get(key, 0) + 1
    return summary


def select_run(file_info: dict[str, Any], run_id: str | None) -> str | None:
    """Select a run ID from file_info based on a preferred run_id."""
    if not file_info:
        return None
    if run_id and run_id in file_info:
        return run_id
    return next(iter(file_info.keys()), None)


def check_efit_data(file_info: dict[str, Any], run_id: str | None = None) -> dict[str, Any]:
    """
    Check for EFIT (equilibrium fitting) data in TRANSP files.

    Returns EFIT-related info for the selected run.
    """
    efit_info: dict[str, Any] = {
        "run_id": None,
        "variables": {},
        "tr_dat_mentions": [],
        "dimensions": {},
        "has_equilibrium": False,
    }

    selected_run = select_run(file_info, run_id)
    if not selected_run:
        return efit_info

    efit_info["run_id"] = selected_run
    run_info = file_info[selected_run]

    if "CDF" in run_info["files"]:
        try:
            import netCDF4

            nc = netCDF4.Dataset(run_info["files"]["CDF"], "r")
            all_vars = list(nc.variables.keys())
            efit_vars = [v for v in all_vars if "efit" in v.lower()]
            psi_vars = [v for v in all_vars if "psi" in v.lower() and "efit" not in v.lower()]
            eq_vars = [v for v in all_vars if "equilibrium" in v.lower() or "equil" in v.lower()]
            flux_vars = [v for v in all_vars if "flux" in v.lower() and "psi" not in v.lower()]

            efit_info["variables"] = {
                "efit_specific": efit_vars,
                "psi_related": psi_vars,
                "equilibrium_related": eq_vars,
                "flux_related": flux_vars,
            }

            for dim_name, dim in nc.dimensions.items():
                if any(key in dim_name.lower() for key in ("r", "z", "psi")):
                    efit_info["dimensions"][dim_name] = len(dim)

            equilibrium_indicators = ["rmag", "zmag", "r0", "bcentr", "psimag", "psilim"]
            for indicator in equilibrium_indicators:
                matching = [v for v in all_vars if indicator in v.lower()]
                if matching:
                    efit_info["has_equilibrium"] = True
                    break

            nc.close()
        except Exception as exc:
            efit_info["variables"]["error"] = str(exc)

    if "TR.DAT" in run_info["files"]:
        try:
            with open(run_info["files"]["TR.DAT"], "r", encoding="utf-8", errors="ignore") as handle:
                for i, line in enumerate(handle, 1):
                    if "efit" in line.lower():
                        efit_info["tr_dat_mentions"].append((i, line.strip()))
        except Exception as exc:
            efit_info["tr_dat_mentions"].append(("error", str(exc)))

    return efit_info
