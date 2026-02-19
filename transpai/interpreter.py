"""High-level TRANSP interpreter workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import csv
import json

import pandas as pd
import numpy as np

from .config import Config
from .explorer import check_efit_data, search_transp_archive, select_run
from .visualizer import (
    extract_equilibrium_from_cdf,
    plot_equilibrium,
    postprocess_equilibrium,
    save_equilibrium_artifacts,
    save_equilibrium_panel_animation,
    save_profiles_panel_animation,
)
from .metrics import compute_equilibrium_metrics


class TranspInterpreter:
    """Run a full TRANSP analysis workflow for a given configuration."""

    def __init__(self, config: Config) -> None:
        self.config = config

    def run(self, *, backend: str = "auto") -> dict[str, Any]:
        """Execute the interpreter pipeline and return results."""
        self._log(1, f"Searching archive for shot {self.config.shot_number}")
        file_info = search_transp_archive(
            self.config.shot_number,
            run_id=self.config.run_id,
            base_path=self.config.base_path,
            verbosity=self.config.verbosity - 1,
        )

        selected_run = select_run(file_info, self.config.run_id)
        if not selected_run:
            raise ValueError("No runs found for the specified shot/run")

        run_info = file_info[selected_run]
        cdf_file = run_info.get("files", {}).get("CDF")
        if not cdf_file:
            raise ValueError(f"No CDF file found for run {selected_run}")

        efit_info = check_efit_data(file_info, selected_run)
        if self.config.verbosity >= 2:
            self._log(2, f"EFIT summary: {efit_info}")

        eq_data = extract_equilibrium_from_cdf(cdf_file, self.config.time_index)
        metrics = compute_equilibrium_metrics(
            eq_data,
            xpoint_method=self.config.xpoint_method,
            lcfs_method=self.config.lcfs_method,
        )
        postprocess = metrics["postprocess"]
        eq_data["metrics"] = metrics
        eq_data["postprocess"] = postprocess
        eq_data["q0"] = metrics["scalars"].get("q0")
        eq_data["q95"] = metrics["scalars"].get("q95")
        eq_data["ne0"] = metrics["scalars"].get("ne0")
        eq_data["ne1"] = metrics["scalars"].get("ne1")
        eq_data["te0"] = metrics["scalars"].get("te0")
        eq_data["te1"] = metrics["scalars"].get("te1")
        visualization = plot_equilibrium(eq_data, backend=backend)

        return {
            "file_info": file_info,
            "run_id": selected_run,
            "efit_info": efit_info,
            "eq_data": eq_data,
            "postprocess": postprocess,
            "visualization": visualization,
        }

    def run_batch(
        self,
        run_list: list[tuple[int, str]],
        *,
        time_index: int | None = None,
        filter_gserror: bool = False,
    ) -> dict[str, Any]:
        """Extract equilibrium data for a list of (shot, run_id) pairs."""
        eq_data_list: list[dict[str, Any]] = []
        errors: list[str] = []
        skipped: list[str] = []
        chosen_time_index = self.config.time_index if time_index is None else time_index

        for shot, run_id in run_list:
            try:
                file_info = search_transp_archive(
                    shot,
                    run_id=run_id,
                    base_path=self.config.base_path,
                    verbosity=self.config.verbosity - 1,
                )
                selected_run = select_run(file_info, run_id)
                if not selected_run:
                    raise ValueError("Run not found in archive")

                run_info = file_info[selected_run]
                cdf_file = run_info.get("files", {}).get("CDF")
                if not cdf_file:
                    raise ValueError("CDF file missing")

                try:
                    import netCDF4

                    nc = netCDF4.Dataset(cdf_file, "r")
                    if "PSIRZ" not in nc.variables:
                        skipped.append(f"{shot}{run_id}: PSIRZ missing")
                        nc.close()
                        continue
                    nc.close()
                except Exception as exc:
                    skipped.append(f"{shot}{run_id}: PSIRZ check failed ({exc})")
                    continue

                eq_data = extract_equilibrium_from_cdf(cdf_file, chosen_time_index)
                if eq_data.get("psirz") is None:
                    skipped.append(f"{shot}{run_id}: PSIRZ empty")
                    continue
                if filter_gserror and eq_data.get("gserror") == -1.0:
                    skipped.append(f"{shot}{run_id}: GSERROR -1")
                    continue
                metrics = compute_equilibrium_metrics(
                    eq_data,
                    xpoint_method=self.config.xpoint_method,
                    lcfs_method=self.config.lcfs_method,
                    include_xpoint_vertices=self.config.include_xpoint_vertices,
                )
                eq_data["metrics"] = metrics
                eq_data["postprocess"] = metrics["postprocess"]
                eq_data["q0"] = metrics["scalars"].get("q0")
                eq_data["q95"] = metrics["scalars"].get("q95")
                eq_data["ne0"] = metrics["scalars"].get("ne0")
                eq_data["ne1"] = metrics["scalars"].get("ne1")
                eq_data["te0"] = metrics["scalars"].get("te0")
                eq_data["te1"] = metrics["scalars"].get("te1")
                eq_data["shot"] = shot
                eq_data["run_id"] = selected_run
                eq_data_list.append(eq_data)
            except Exception as exc:
                errors.append(f"{shot}{run_id}: {exc}")

        self._log(
            1,
            f"Batch summary: included={len(eq_data_list)} skipped={len(skipped)} errors={len(errors)}",
        )
        return {"eq_data_list": eq_data_list, "errors": errors, "skipped": skipped}

    def save_batch_artifacts(
        self,
        run_list: list[tuple[int, str]],
        *,
        artifacts_dir: str,
        base_name: str = "equilibria_first10",
        fps: int = 6,
        bitrate: int = 5000,
        save_gif: bool = True,
        time_index: int | None = None,
        save_report: bool = False,
        report_formats: tuple[str, ...] = ("csv", "json"),
        save_panel_animation: bool = False,
        save_profiles_animation: bool = False,
        save_zarr: bool = False,
        zarr_path: str | None = None,
        save_hdf5: bool = False,
        hdf5_path: str | None = None,
        filter_gserror: bool = False,
        frame_hold: float = 1.5,
    ) -> dict[str, Any]:
        """Run batch extraction and save animation artifacts."""
        batch = self.run_batch(run_list, time_index=time_index, filter_gserror=filter_gserror)
        eq_data_list = batch["eq_data_list"]
        labels = [f"{eq['shot']}{eq['run_id']}" for eq in eq_data_list]
        batch_dir = Path(artifacts_dir) / base_name
        batch_dir.mkdir(parents=True, exist_ok=True)
        artifacts = save_equilibrium_artifacts(
            eq_data_list,
            labels,
            batch_dir,
            base_name=base_name,
            fps=fps,
            bitrate=bitrate,
            save_gif=False,
        )
        if eq_data_list:
            runs_payload = {
                "runs": [(eq.get("shot"), eq.get("run_id")) for eq in eq_data_list],
                "skipped": batch["skipped"],
                "errors": batch["errors"],
            }
            (batch_dir / f"{base_name}_runs.json").write_text(json.dumps(runs_payload, indent=2))
            with (batch_dir / f"{base_name}_runs.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["shot", "run_id"])
                for eq in eq_data_list:
                    writer.writerow([eq.get("shot"), eq.get("run_id")])
        report_paths: dict[str, Path] = {}
        panel_path: Path | None = None
        profiles_path: Path | None = None
        zarr_output: Path | None = None
        hdf5_output: Path | None = None
        if save_report:
            report_paths = self.save_batch_report(
                eq_data_list,
                artifacts_dir=str(batch_dir),
                base_name=base_name,
                formats=report_formats,
            )
        if save_panel_animation:
            panel_path = save_equilibrium_panel_animation(
                eq_data_list,
                labels,
                batch_dir / f"{base_name}_panel.mp4",
                fps=fps,
                bitrate=bitrate,
                frame_hold=frame_hold,
                save_gif=save_gif,
            )
        if save_profiles_animation:
            profiles_path = save_profiles_panel_animation(
                eq_data_list,
                labels,
                batch_dir / f"{base_name}_profiles.mp4",
                fps=fps,
                bitrate=bitrate,
            )
        if save_zarr:
            target = zarr_path or str(batch_dir / "transp_runs.zarr")
            zarr_output = self.save_batch_zarr(eq_data_list, output_path=target)
        if save_hdf5:
            target = hdf5_path or str(batch_dir / "transp_runs.h5")
            hdf5_output = self.save_batch_hdf5(eq_data_list, output_path=target)
        return {
            "artifacts": artifacts,
            "report": report_paths,
            "panel_animation": panel_path,
            "profiles_animation": profiles_path,
            "zarr": zarr_output,
            "hdf5": hdf5_output,
            "errors": batch["errors"],
        }

    def save_batch_report(
        self,
        eq_data_list: list[dict[str, Any]],
        *,
        artifacts_dir: str,
        base_name: str = "equilibria_first10",
        formats: tuple[str, ...] = ("csv", "json"),
    ) -> dict[str, Path]:
        """Write batch Miller parameters and diverted classification to CSV/JSON."""
        artifacts_path = Path(artifacts_dir)
        artifacts_path.mkdir(parents=True, exist_ok=True)
        rows = []
        for eq in eq_data_list:
            metrics = eq.get("metrics") or compute_equilibrium_metrics(
                eq,
                xpoint_method=self.config.xpoint_method,
                lcfs_method=self.config.lcfs_method,
            )
            post = metrics["postprocess"]
            scalars = metrics["scalars"]

            # Calculate aspect ratio
            aspect_ratio = None
            if scalars.get("R0") and scalars.get("a") and scalars.get("a") > 0:
                aspect_ratio = scalars.get("R0") / scalars.get("a")
            
            row = {
                # Identification
                "shot": eq.get("shot"),
                "run_id": eq.get("run_id"),
                "time": eq.get("time"),
                
                # Safety factors
                "q0": scalars.get("q0"),
                "q95": scalars.get("q95"),
                "q_min": eq.get("q_min"),
                
                # Beta parameters (Stefan's focus)
                "betan": eq.get("betan"),
                "betap": eq.get("betap"),
                
                # Inductance
                "li": eq.get("li"),
                
                # Current and field
                "ip": eq.get("ip"),
                "bt": eq.get("bcentr"),
                
                # Power
                "pinj": eq.get("pinj"),
                "pnbi": eq.get("pnbi"),
                "prf": eq.get("prf"),
                
                # Density and temperature
                "ne_avg": eq.get("ne_avg"),
                "te_avg": eq.get("te_avg"),
                "ne0": scalars.get("ne0"),
                "ne1": scalars.get("ne1"),
                "te0": scalars.get("te0"),
                "te1": scalars.get("te1"),
                
                # Stored energy
                "stored_energy": eq.get("stored_energy"),
                
                # Non-inductive current
                "noninductive_fraction": eq.get("noninductive_fraction"),
                "inbi": eq.get("inbi"),
                "irf": eq.get("irf"),
                "ibs": eq.get("ibs"),
                
                # Pressure peaking
                "pressure_peaking": eq.get("pressure_peaking"),
                
                # Neutron emission
                "neutron_rate": eq.get("neutron_rate"),
                
                # Geometry
                "R0": scalars.get("R0"),
                "a": scalars.get("a"),
                "aspect_ratio": aspect_ratio,
                "kappa": scalars.get("kappa"),
                "delta_avg": scalars.get("delta_avg"),
                "delta_upper": scalars.get("delta_upper"),
                "delta_lower": scalars.get("delta_lower"),
                "dRsep_outboard": scalars.get("dRsep_outboard"),
                "is_diverted": post.get("is_diverted"),
                "volume": eq.get("volume"),
                "area": eq.get("area"),
                "xpoint_count": scalars.get("xpoint_count"),
                "strike_count": scalars.get("strike_count"),
                
                # Quality metric
                "gserror": eq.get("gserror"),
            }
            rows.append(row)

        report_paths: dict[str, Path] = {}
        df = pd.DataFrame(rows)
        if "csv" in formats:
            if base_name:
                csv_path = artifacts_path / f"{base_name}_report.csv"
            else:
                csv_path = artifacts_path / "report.csv"
            df.to_csv(csv_path, index=False)
            report_paths["csv"] = csv_path
        if "json" in formats:
            if base_name:
                json_path = artifacts_path / f"{base_name}_report.json"
            else:
                json_path = artifacts_path / "report.json"
            json_path.write_text(json.dumps(rows, indent=2))
            report_paths["json"] = json_path
        return report_paths

    def save_batch_zarr(
        self,
        eq_data_list: list[dict[str, Any]],
        *,
        output_path: str,
    ) -> Path:
        """Write equilibrium data and profiles to a consolidated Zarr store."""
        import zarr

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        root = zarr.open_group(output, mode="a")

        def _write_array(group: zarr.Group, name: str, values: Any) -> None:
            if values is None:
                return
            arr = np.asarray(values)
            group.create_dataset(name, shape=arr.shape, dtype=arr.dtype, data=arr, overwrite=True)

        def _profile_value(profiles: dict[str, Any], key: str, x0: float) -> float | None:
            values = profiles.get(key)
            if values is None:
                return None
            axis = profiles.get("axis_map", {}).get(key, profiles.get("axis"))
            if axis is None or len(axis) != len(values):
                return None
            return float(np.interp(x0, axis, values))

        shot_ids: list[int | None] = []
        run_ids: list[str] = []
        shot_run_ids: list[str] = []

        for eq in eq_data_list:
            shot = eq.get("shot")
            run_id = eq.get("run_id")
            time_index = eq.get("time_index")
            shot_ids.append(shot)
            run_ids.append("" if run_id is None else str(run_id))
            if shot is None or run_id is None:
                shot_run_ids.append("")
            else:
                shot_run_ids.append(f"{shot}{run_id}")
            key = f"{shot}_{run_id}" if shot and run_id else "run"
            if time_index is not None:
                key = f"{key}_t{time_index}"
            if key in root:
                del root[key]
            grp = root.create_group(key)

            metrics = eq.get("metrics") or compute_equilibrium_metrics(
                eq,
                xpoint_method=self.config.xpoint_method,
                lcfs_method=self.config.lcfs_method,
            )
            post = metrics["postprocess"]
            scalars = metrics["scalars"]
            profiles = eq.get("profiles", {})

            grp.attrs.update(
                {
                    "shot": shot,
                    "run_id": run_id,
                    "time_index": time_index,
                    "time": eq.get("time"),
                    "gserror": eq.get("gserror"),
                    "is_converged": None
                    if eq.get("gserror") is None
                    else bool(eq.get("gserror") != -1.0),
                    "axis_r": post.get("axis_r"),
                    "axis_z": post.get("axis_z"),
                    "psiaxis": post.get("psiaxis"),
                    "R0": scalars.get("R0"),
                    "a": scalars.get("a"),
                    "kappa": scalars.get("kappa"),
                    "delta": scalars.get("delta_avg"),
                    "dRsep": scalars.get("dRsep_outboard"),
                    "inner_gap_wall": post.get("inner_gap_wall"),
                    "outer_gap_wall": post.get("outer_gap_wall"),
                    "q0": scalars.get("q0"),
                    "q95": scalars.get("q95"),
                    "ne0": scalars.get("ne0"),
                    "ne1": scalars.get("ne1"),
                    "te0": scalars.get("te0"),
                    "te1": scalars.get("te1"),
                    "p0": _profile_value(profiles, "p", 0.0),
                    "p95": _profile_value(profiles, "p", 0.95),
                    "nemax": float(np.nanmax(profiles["ne"])) if "ne" in profiles else None,
                    "temax": float(np.nanmax(profiles["te"])) if "te" in profiles else None,
                    "xpoint_count": scalars.get("xpoint_count"),
                    "strike_count": scalars.get("strike_count"),
                }
            )

            _write_array(grp, "rgrid", eq.get("rgrid"))
            _write_array(grp, "zgrid", eq.get("zgrid"))
            _write_array(grp, "psirz", eq.get("psirz"))

            geometry = grp.create_group("geometry")
            _write_array(geometry, "lcfs_r", post.get("lcfs_r"))
            _write_array(geometry, "lcfs_z", post.get("lcfs_z"))
            _write_array(geometry, "wall_r", post.get("wall_r"))
            _write_array(geometry, "wall_z", post.get("wall_z"))
            _write_array(geometry, "separatrix_r", post.get("separatrix_r"))
            _write_array(geometry, "separatrix_z", post.get("separatrix_z"))

            sep_contours = geometry.create_group("separatrix_contours")
            for idx, contour in enumerate(post.get("separatrix_contours", [])):
                cgrp = sep_contours.create_group(f"contour_{idx}")
                _write_array(cgrp, "r", contour.get("r"))
                _write_array(cgrp, "z", contour.get("z"))
                cgrp.attrs["psi"] = contour.get("psi")

            xpoints = post.get("xpoints", [])
            if xpoints:
                _write_array(geometry, "xpoints_r", [xp["r"] for xp in xpoints])
                _write_array(geometry, "xpoints_z", [xp["z"] for xp in xpoints])
                _write_array(geometry, "xpoints_psi", [xp["psi"] for xp in xpoints])

            _write_array(geometry, "rstrike", post.get("rstrike"))
            _write_array(geometry, "zstrike", post.get("zstrike"))

            profiles_group = grp.create_group("profiles")
            for key in ("ne", "te", "p", "q", "j", "f", "ffprime", "pprime"):
                _write_array(profiles_group, key, profiles.get(key))
                axis = profiles.get("axis_map", {}).get(key, profiles.get("axis"))
                if axis is not None:
                    _write_array(profiles_group, f"{key}_axis", axis)
            if profiles.get("axis") is not None:
                _write_array(profiles_group, "axis", profiles.get("axis"))
            if profiles.get("axis_label") is not None:
                profiles_group.attrs["axis_label"] = profiles.get("axis_label")

        shot_ids_arr = np.array([s if s is not None else -1 for s in shot_ids], dtype="int64")
        run_ids_arr = np.array(run_ids, dtype=str)
        shot_run_ids_arr = np.array(shot_run_ids, dtype=str)
        root.create_dataset(
            "shot_ids",
            shape=shot_ids_arr.shape,
            dtype=shot_ids_arr.dtype,
            data=shot_ids_arr,
            overwrite=True,
        )
        root.create_dataset(
            "run_ids",
            shape=run_ids_arr.shape,
            dtype=run_ids_arr.dtype,
            data=run_ids_arr,
            overwrite=True,
        )
        root.create_dataset(
            "shot_run_ids",
            shape=shot_run_ids_arr.shape,
            dtype=shot_run_ids_arr.dtype,
            data=shot_run_ids_arr,
            overwrite=True,
        )

        return output

    def save_batch_hdf5(
        self,
        eq_data_list: list[dict[str, Any]],
        *,
        output_path: str,
    ) -> Path:
        """Write equilibrium data and profiles to an HDF5 file."""
        import h5py

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        def _write_array(group: h5py.Group, name: str, values: Any) -> None:
            if values is None:
                return
            arr = np.asarray(values)
            group.create_dataset(name, data=arr)

        def _write_string_array(group: h5py.Group, name: str, values: list[str]) -> None:
            dt = h5py.string_dtype(encoding="utf-8")
            group.create_dataset(name, data=np.array(values, dtype=object), dtype=dt)

        run_ids: list[str] = []

        with h5py.File(output, "w") as handle:
            runs_group = handle.create_group("runs")

            for idx, eq in enumerate(eq_data_list):
                metrics = eq.get("metrics") or compute_equilibrium_metrics(
                eq,
                xpoint_method=self.config.xpoint_method,
                lcfs_method=self.config.lcfs_method,
            )
                post = metrics["postprocess"]
                scalars = metrics["scalars"]
                profiles = metrics["profiles"]

                run_id = scalars.get("run_id")
                shot = scalars.get("shot")
                run_id_str = f"{shot}{run_id}" if shot is not None and run_id is not None else ""
                run_ids.append(run_id_str)

                run_group = runs_group.create_group(str(idx))
                scalars_group = run_group.create_group("scalars")
                for key, value in scalars.items():
                    if value is None:
                        continue
                    if isinstance(value, str):
                        _write_string_array(scalars_group, key, [value])
                    else:
                        scalars_group.create_dataset(key, data=value)
                if run_id_str:
                    _write_string_array(scalars_group, "run_id_full", [run_id_str])

                geometry = run_group.create_group("geometry")
                _write_array(geometry, "lcfs_r", post.get("lcfs_r"))
                _write_array(geometry, "lcfs_z", post.get("lcfs_z"))
                _write_array(geometry, "separatrix_r", post.get("separatrix_r"))
                _write_array(geometry, "separatrix_z", post.get("separatrix_z"))
                _write_array(geometry, "rstrike", post.get("rstrike"))
                _write_array(geometry, "zstrike", post.get("zstrike"))

                xpoints = post.get("xpoints", [])
                if xpoints:
                    _write_array(geometry, "xpoints_r", [xp["r"] for xp in xpoints])
                    _write_array(geometry, "xpoints_z", [xp["z"] for xp in xpoints])
                    _write_array(geometry, "xpoints_psi", [xp["psi"] for xp in xpoints])

                sep_contours = geometry.create_group("separatrix_contours")
                for cidx, contour in enumerate(post.get("separatrix_contours", [])):
                    cgrp = sep_contours.create_group(str(cidx))
                    _write_array(cgrp, "r", contour.get("r"))
                    _write_array(cgrp, "z", contour.get("z"))
                    if contour.get("psi") is not None:
                        cgrp.attrs["psi"] = contour.get("psi")

                profiles_group = run_group.create_group("profiles")
                for key in ("q", "f", "ffprime", "pprime", "ne", "te"):
                    _write_array(profiles_group, key, profiles.get(key))
                    axis = profiles.get("axis_map", {}).get(key)
                    if axis is not None:
                        _write_array(profiles_group, f"{key}_axis", axis)
                axis_default = eq.get("profiles", {}).get("axis")
                if axis_default is not None:
                    _write_array(profiles_group, "axis", axis_default)
                axis_label = eq.get("profiles", {}).get("axis_label")
                if axis_label is not None:
                    profiles_group.attrs["axis_label"] = axis_label

            _write_string_array(handle, "run_ids", run_ids)

        return output

    def save_time_evolution_animation(
        self,
        shot: int,
        run_id: str,
        *,
        artifacts_dir: str,
        base_name: str = "equilibria_time",
        fps: int = 6,
        bitrate: int = 5000,
        frame_count: int = 100,
    ) -> Path:
        """Save a time-evolution panel animation for a single run."""
        import netCDF4

        file_info = search_transp_archive(
            shot,
            run_id=run_id,
            base_path=self.config.base_path,
            verbosity=self.config.verbosity - 1,
        )
        selected_run = select_run(file_info, run_id)
        if not selected_run:
            raise ValueError("Run not found in archive")
        run_info = file_info[selected_run]
        cdf_file = run_info.get("files", {}).get("CDF")
        if not cdf_file:
            raise ValueError("CDF file missing")

        nc = netCDF4.Dataset(cdf_file, "r")
        time_var = "TIME" if "TIME" in nc.variables else "TIME3" if "TIME3" in nc.variables else None
        time_len = len(nc.variables[time_var]) if time_var else 1
        nc.close()

        if time_len <= 1:
            indices = [0]
        else:
            indices = sorted(set(np.linspace(0, time_len - 1, frame_count, dtype=int).tolist()))

        eq_data_list = []
        for idx in indices:
            eq_data = extract_equilibrium_from_cdf(cdf_file, idx)
            if eq_data.get("psirz") is None:
                continue
            eq_data["postprocess"] = postprocess_equilibrium(eq_data)
            eq_data["shot"] = shot
            eq_data["run_id"] = selected_run
            eq_data_list.append(eq_data)

        if not eq_data_list:
            raise ValueError("No valid equilibrium data for time evolution.")

        labels = [f"{shot}{selected_run}" for _ in eq_data_list]
        output_path = Path(artifacts_dir) / f"{base_name}_panel.mp4"
        return save_equilibrium_panel_animation(
            eq_data_list,
            labels,
            output_path,
            fps=fps,
            bitrate=bitrate,
            show_time_annotation=True,
        )

    def _log(self, level: int, message: str) -> None:
        if self.config.verbosity >= level:
            print(message)
