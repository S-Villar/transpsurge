"""Shared equilibrium metric calculations for reporting and storage."""

from __future__ import annotations

from typing import Any

import numpy as np

from .visualizer import postprocess_equilibrium


def _profile_axis(profiles: dict[str, Any], key: str) -> np.ndarray | None:
    axis = profiles.get("axis_map", {}).get(key, profiles.get("axis"))
    if axis is None:
        return None
    axis = np.asarray(axis)
    if axis.ndim != 1:
        return None
    return axis


def _profile_value_at(profiles: dict[str, Any], key: str, x0: float) -> float | None:
    values = profiles.get(key)
    if values is None:
        return None
    values = np.asarray(values)
    axis = _profile_axis(profiles, key)
    if axis is None or len(axis) != len(values):
        return None
    axis_min = float(np.nanmin(axis))
    axis_max = float(np.nanmax(axis))
    if axis_min <= x0 <= axis_max:
        return float(np.interp(x0, axis, values))
    if x0 <= axis_min:
        return float(values[0])
    if x0 >= axis_max:
        return float(values[-1])
    return None


def compute_equilibrium_metrics(
    eq_data: dict[str, Any],
    *,
    xpoint_method: str = "legacy",
    lcfs_method: str = "legacy",
    include_xpoint_vertices: bool = False,
) -> dict[str, Any]:
    """Compute derived scalars, profiles, and geometry outputs for a run."""
    post = eq_data.get("postprocess") or postprocess_equilibrium(
        eq_data,
        xpoint_method=xpoint_method,
        lcfs_method=lcfs_method,
        include_xpoint_vertices=include_xpoint_vertices,
    )
    profiles = eq_data.get("profiles", {})

    q0_val = eq_data.get("q0")
    q95_val = eq_data.get("q95")
    q_axis = _profile_axis(profiles, "q")
    q_vals = profiles.get("q")
    if q_axis is not None and q_vals is not None and len(q_axis) == len(q_vals):
        q0_val = _profile_value_at(profiles, "q", 0.0)
        q95_val = _profile_value_at(profiles, "q", 0.95)

    ne0 = _profile_value_at(profiles, "ne", 0.0)
    ne1 = _profile_value_at(profiles, "ne", 1.0)
    te0 = _profile_value_at(profiles, "te", 0.0)
    te1 = _profile_value_at(profiles, "te", 1.0)

    xpoints = post.get("xpoints", []) or []
    rstrike = post.get("rstrike")
    zstrike = post.get("zstrike")

    metrics = {
        "scalars": {
            "shot": eq_data.get("shot"),
            "run_id": eq_data.get("run_id"),
            "time": eq_data.get("time"),
            "time_index": eq_data.get("time_index"),
            "R0": post.get("R0"),
            "a": post.get("a"),
            "kappa": post.get("kappa"),
            "delta_avg": post.get("delta_avg"),
            "delta_upper": post.get("delta_upper"),
            "delta_lower": post.get("delta_lower"),
            "dRsep_outboard": post.get("dRsep_outboard"),
            "q0": q0_val,
            "q95": q95_val,
            "ne0": ne0,
            "ne1": ne1,
            "te0": te0,
            "te1": te1,
            "xpoint_count": len(xpoints),
            "strike_count": 0
            if rstrike is None or zstrike is None
            else int(min(len(rstrike), len(zstrike))),
        },
        "profiles": {
            "q": profiles.get("q"),
            "f": profiles.get("f"),
            "ffprime": profiles.get("ffprime"),
            "pprime": profiles.get("pprime"),
            "ne": profiles.get("ne"),
            "te": profiles.get("te"),
            "axis_map": profiles.get("axis_map", {}),
            "axis_label_map": profiles.get("axis_label_map", {}),
        },
        "geometry": {
            "separatrix_r": post.get("separatrix_r"),
            "separatrix_z": post.get("separatrix_z"),
            "separatrix_contours": post.get("separatrix_contours", []),
            "xpoints": xpoints,
            "rstrike": rstrike,
            "zstrike": zstrike,
        },
        "postprocess": post,
    }
    return metrics
