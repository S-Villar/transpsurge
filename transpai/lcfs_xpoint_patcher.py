"""
Local LCFS X-point patcher for plotting.

Repairs the separatrix geometry only inside a tiny window around a known X-point
where the contour becomes noisy/incomplete. Fits the four separatrix branches
just outside the window and stitches them through the X-point. The physical ψ
field is unchanged; this is a geometric postprocess for LCFS visualization.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

import numpy as np


def find_polynomial_intersection(
    r_of_z: Callable[[float], float],
    z_of_r: Callable[[float], float],
    r_init: float,
    z_init: float,
    max_iter: int = 30,
    tol: float = 1e-12,
) -> tuple[float, float]:
    """
    Find the intersection of two polynomials given as R(Z) and Z(R).

    Uses fixed-point iteration: R' = r_of_z(Z), Z' = z_of_r(R').
    Returns (R, Z) at convergence.
    """
    rx, zx = float(r_init), float(z_init)
    for _ in range(max_iter):
        zx_new = float(z_of_r(rx))
        rx_new = float(r_of_z(zx_new))
        if abs(rx_new - rx) < tol and abs(zx_new - zx) < tol:
            return rx_new, zx_new
        rx, zx = rx_new, zx_new
    return rx, zx


def patch_lcfs_near_xpoint(
    R_lcfs: np.ndarray,
    Z_lcfs: np.ndarray,
    Rx: float,
    Zx: float,
    *,
    r_in_cells: float = 2.0,
    r_out_cells: float = 7.0,
    core_exclude_cells: float = 1.0,
    blend_width_cells: float = 1.5,
    method: Literal["parametric_spline", "polyfit_axiswise", "gridded"] = "gridded",
    poly_order: int = 4,
    grid_dR: float = 0.01,
    grid_dZ: float = 0.01,
    debug: bool = False,
) -> dict[str, Any]:
    """
    Patch the LCFS polyline near an X-point by fitting connectors through the noisy core.

    Uses only points in the annulus r_in_cells <= r <= r_out_cells (in cell units),
    fits two connectors (north↔south, east↔west), and replaces the core segment.

    Returns dict with:
        R_patched, Z_patched: patched polyline
        Rx_refined, Zx_refined: intersection of connectors
        success: bool
        metrics: {dmin_to_x, splice_tangent_jump, closedness, num_branches_found}
        debug_artifacts: (if debug) branches, fits, masks
    """
    R_lcfs = np.asarray(R_lcfs, dtype=float).ravel()
    Z_lcfs = np.asarray(Z_lcfs, dtype=float).ravel()
    if R_lcfs.size != Z_lcfs.size or R_lcfs.size < 10:
        return _fail_result(R_lcfs, Z_lcfs, Rx, Zx, "insufficient points")

    x = (R_lcfs - Rx) / grid_dR
    y = (Z_lcfs - Zx) / grid_dZ
    r = np.sqrt(x**2 + y**2)
    theta = np.arctan2(y, x)

    # Points 2-7 cells from X-point, excluding the 2x2 cell region around X-point
    outside_core = np.maximum(np.abs(x), np.abs(y)) > core_exclude_cells
    annulus_mask = (r >= r_in_cells) & (r <= r_out_cells) & outside_core
    core_mask = r < r_in_cells
    blend_mask = (r >= r_in_cells) & (r < r_in_cells + blend_width_cells)

    if annulus_mask.sum() < 20:
        return _fail_result(R_lcfs, Z_lcfs, Rx, Zx, "insufficient annulus points")

    x_ann = x[annulus_mask]
    y_ann = y[annulus_mask]
    r_ann = r[annulus_mask]
    theta_ann = theta[annulus_mask]

    branch_result = _identify_four_branches(
        x, y, r, theta,
        annulus_mask,
        R_lcfs, Z_lcfs,
        Rx, Zx, grid_dR, grid_dZ,
        n_min=10,
    )
    if branch_result is None:
        return _fail_result(R_lcfs, Z_lcfs, Rx, Zx, "could not identify 4 branches")

    (north, south, east, west), label_points = branch_result
    if debug:
        debug_artifacts = {"branches": branches, "annulus_mask": annulus_mask, "core_mask": core_mask}
    else:
        debug_artifacts = None

    sigma = 1.5
    weights = np.exp(-((r_ann - r_in_cells) ** 2) / (2 * sigma**2))

    connector_points_phys = None
    if method == "parametric_spline":
        connectors, Rx_ref, Zx_ref = _fit_connectors_spline(
            north, south, east, west,
            x_ann, y_ann, r_ann, theta_ann, weights,
            r_in_cells, grid_dR, grid_dZ, Rx, Zx,
        )
    elif method == "gridded":
        result_gridded = _fit_connectors_gridded(
            north, south, east, west,
            r_in_cells, r_out_cells, grid_dR, grid_dZ, Rx, Zx,
            poly_order=poly_order,
        )
        if result_gridded[0] is None:
            connectors, Rx_ref, Zx_ref = None, Rx, Zx
            connector_points_phys = None
        else:
            connectors, Rx_ref, Zx_ref, connector_points_phys = result_gridded
            # Fallback to lower order if overflow produced NaN
            if (poly_order > 2 and (not np.isfinite(Rx_ref) or not np.isfinite(Zx_ref))):
                result_fb = _fit_connectors_gridded(
                    north, south, east, west,
                    r_in_cells, r_out_cells, grid_dR, grid_dZ, Rx, Zx,
                    poly_order=2,
                )
                if result_fb[0] is not None and np.isfinite(result_fb[1]) and np.isfinite(result_fb[2]):
                    connectors, Rx_ref, Zx_ref, connector_points_phys = result_fb
    else:
        connectors, Rx_ref, Zx_ref = _fit_connectors_polyfit(
            north, south, east, west,
            x_ann, y_ann, r_ann, theta_ann, weights,
            r_in_cells, grid_dR, grid_dZ, Rx, Zx,
        )

    branches_phys = [
        np.column_stack([Rx + b[:, 0] * grid_dR, Zx + b[:, 1] * grid_dZ])
        for b in (north, south, east, west)
    ]

    if connectors is None:
        out = _fail_result(R_lcfs, Z_lcfs, Rx, Zx, "connector fit failed", debug_artifacts)
        out["branches_phys"] = branches_phys
        out["label_points"] = label_points
        return out

    R_patched, Z_patched = _stitch_polyline(
        R_lcfs, Z_lcfs,
        x, y, r, core_mask, blend_mask,
        connectors, Rx_ref, Zx_ref,
        r_in_cells, blend_width_cells,
        grid_dR, grid_dZ,
    )

    if R_patched is None:
        out = _fail_result(R_lcfs, Z_lcfs, Rx, Zx, "stitch failed", debug_artifacts)
        out["branches_phys"] = branches_phys
        out["label_points"] = label_points
        return out

    metrics = _compute_metrics(R_patched, Z_patched, Rx_ref, Zx_ref, grid_dR, grid_dZ)
    success = (
        metrics["num_branches_found"] == 4
        and metrics["dmin_to_x"] <= 0.5 * min(grid_dR, grid_dZ)
        and metrics["closedness"] <= 1.0 * min(grid_dR, grid_dZ)
    )

    result: dict[str, Any] = {
        "R_patched": R_patched,
        "Z_patched": Z_patched,
        "Rx_refined": Rx_ref,
        "Zx_refined": Zx_ref,
        "success": success,
        "metrics": metrics,
    }
    if debug_artifacts is not None:
        result["debug_artifacts"] = debug_artifacts
    result["branches_phys"] = branches_phys
    result["label_points"] = label_points
    if connector_points_phys is not None:
        result["connector_points_phys"] = connector_points_phys
    return result


def regularize_separatrix_and_xpoints(
    R_lcfs: np.ndarray,
    Z_lcfs: np.ndarray,
    xpoints: list[dict[str, Any]],
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    *,
    r_in_cells: float = 2.5,
    r_out_cells: float = 7.0,
    method: str = "gridded",
    poly_order: int = 4,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Build regularized separatrix: original points except near X-points, replaced by
    connector curve points and the polynomial intersection (regularized X-point).

    Returns (R_reg, Z_reg, xpoints_reg) where xpoints_reg have r,z from patch intersection.
    """
    R_lcfs = np.asarray(R_lcfs, dtype=float).ravel()
    Z_lcfs = np.asarray(Z_lcfs, dtype=float).ravel()
    if R_lcfs.size != Z_lcfs.size or R_lcfs.size < 10 or not xpoints:
        return R_lcfs.copy(), Z_lcfs.copy(), [dict(x) for x in xpoints]

    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    R_cur = R_lcfs.copy()
    Z_cur = Z_lcfs.copy()
    xpoints_reg: list[dict[str, Any]] = []

    for xpt in xpoints:
        Rx = float(xpt.get("r", 0))
        Zx = float(xpt.get("z", 0))
        patched = patch_lcfs_near_xpoint(
            R_cur, Z_cur,
            Rx, Zx,
            r_in_cells=r_in_cells,
            r_out_cells=r_out_cells,
            core_exclude_cells=1.0,
            blend_width_cells=1.5,
            method=method,
            poly_order=poly_order,
            grid_dR=dr,
            grid_dZ=dz,
        )
        R_patched = patched.get("R_patched")
        Z_patched = patched.get("Z_patched")
        Rx_ref = patched.get("Rx_refined")
        Zx_ref = patched.get("Zx_refined")
        if R_patched is not None and Z_patched is not None:
            R_cur = np.asarray(R_patched, dtype=float).ravel()
            Z_cur = np.asarray(Z_patched, dtype=float).ravel()
        xpt_reg = dict(xpt)
        if Rx_ref is not None and Zx_ref is not None and np.isfinite(Rx_ref) and np.isfinite(Zx_ref):
            xpt_reg["r"] = float(Rx_ref)
            xpt_reg["z"] = float(Zx_ref)
        xpoints_reg.append(xpt_reg)

    return R_cur, Z_cur, xpoints_reg


def _fail_result(
    R: np.ndarray,
    Z: np.ndarray,
    Rx: float,
    Zx: float,
    reason: str = "",
    debug_artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "R_patched": np.array(R),
        "Z_patched": np.array(Z),
        "Rx_refined": Rx,
        "Zx_refined": Zx,
        "success": False,
        "metrics": {
            "dmin_to_x": float("nan"),
            "splice_tangent_jump": float("nan"),
            "closedness": float("nan"),
            "num_branches_found": 0,
            "fail_reason": reason,
        },
    }
    if debug_artifacts is not None:
        out["debug_artifacts"] = debug_artifacts
    return out


def _contiguous_annulus_runs(annulus_mask: np.ndarray, n: int) -> list[list[int]]:
    """Find contiguous runs of indices in the annulus along the closed polyline."""
    runs: list[list[int]] = []
    used = np.zeros(n, dtype=bool)
    for start in range(n):
        if not annulus_mask[start] or used[start]:
            continue
        run: list[int] = []
        i = start
        for _ in range(n):
            if annulus_mask[i] and not used[i]:
                run.append(i)
                used[i] = True
                i = (i + 1) % n
            else:
                break
        if run:
            runs.append(run)
    return runs


def _identify_four_branches(
    x: np.ndarray,
    y: np.ndarray,
    r: np.ndarray,
    theta: np.ndarray,
    annulus_mask: np.ndarray,
    R_lcfs: np.ndarray,
    Z_lcfs: np.ndarray,
    Rx: float,
    Zx: float,
    grid_dR: float,
    grid_dZ: float,
    n_min: int = 10,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, tuple[float, float]] | None]:
    """Identify 4 branches by polyline connectivity, assign N/E/W/S by physical coordinates.

    Connectivity: walk the LCFS polyline and find 4 contiguous arcs in the annulus.
    Assign N/S/E/W by comparing physical (R,Z): N=max Z, S=min Z, E=max R, W=min R.
    Returns (north, south, east, west) and label_points dict for plotting.
    """
    n = len(R_lcfs)
    runs = _contiguous_annulus_runs(annulus_mask, n)

    # Multi-X-point: contour passes through each X-point once → 2 runs (2 arms).
    # Split each run at the point closest to X-point to get 4 segments.
    from_2_runs = False
    if len(runs) == 2 and all(len(r) >= 4 for r in runs):
        segments: list[list[int]] = []
        for run in runs:
            R_run = R_lcfs[run]
            Z_run = Z_lcfs[run]
            d2 = (R_run - Rx) ** 2 + (Z_run - Zx) ** 2
            i_min = np.argmin(d2)
            seg1 = run[: i_min + 1]
            seg2 = run[i_min:]
            if len(seg1) >= 2:
                segments.append(seg1)
            if len(seg2) >= 2:
                segments.append(seg2)
        if len(segments) == 4:
            runs = segments
            from_2_runs = True

    if len(runs) == 4 and all(len(r) >= 3 for r in runs):
        # Representative point per run: closest to X-point (physical coords)
        repr_pts: list[tuple[float, float]] = []
        for run in runs:
            R_run = R_lcfs[run]
            Z_run = Z_lcfs[run]
            d2 = (R_run - Rx) ** 2 + (Z_run - Zx) ** 2
            i_min = np.argmin(d2)
            repr_pts.append((float(R_run[i_min]), float(Z_run[i_min])))

        # Opposite pairs: from 4 runs naturally, (0,2) and (1,3); from 2-run split, try both.
        if from_2_runs:
            pair_ns, pair_ew = (0, 1), (2, 3)
        else:
            pair_ns, pair_ew = (0, 2), (1, 3)
        i0, i1 = pair_ns
        i2, i3 = pair_ew
        if repr_pts[i0][1] >= repr_pts[i1][1]:
            i_N, i_S = i0, i1
        else:
            i_N, i_S = i1, i0
        if repr_pts[i2][0] >= repr_pts[i3][0]:
            i_E, i_W = i2, i3
        else:
            i_E, i_W = i3, i2

        label_points: dict[str, tuple[float, float]] = {
            "N": repr_pts[i_N],
            "S": repr_pts[i_S],
            "E": repr_pts[i_E],
            "W": repr_pts[i_W],
        }

        def run_to_branch(indices: list[int]) -> np.ndarray:
            xs = x[indices]
            ys = y[indices]
            rs = r[indices]
            order = np.argsort(rs)
            return np.column_stack([xs[order], ys[order]])

        north = run_to_branch(runs[i_N])
        south = run_to_branch(runs[i_S])
        east = run_to_branch(runs[i_E])
        west = run_to_branch(runs[i_W])
        return (north, south, east, west), label_points

    # Fallback: angle-based clustering (original logic)
    annulus_idx = np.where(annulus_mask)[0]
    x_ann = x[annulus_mask]
    y_ann = y[annulus_mask]
    r_ann = r[annulus_mask]
    theta_ann = theta[annulus_mask]

    north_idx: list[int] = []
    south_idx: list[int] = []
    east_idx: list[int] = []
    west_idx: list[int] = []

    for i in range(len(theta_ann)):
        t = theta_ann[i]
        if t >= np.pi / 4 and t < 3 * np.pi / 4:
            north_idx.append(i)
        elif t >= -3 * np.pi / 4 and t < -np.pi / 4:
            south_idx.append(i)
        elif t >= -np.pi / 4 and t < np.pi / 4:
            east_idx.append(i)
        else:
            west_idx.append(i)

    if any(len(idx_list) < n_min for idx_list in [north_idx, south_idx, east_idx, west_idx]):
        t_sorted = np.argsort(theta_ann)
        n_ann = len(theta_ann)
        q = n_ann // 4
        north_idx = t_sorted[:q].tolist()
        east_idx = t_sorted[q : 2 * q].tolist()
        south_idx = t_sorted[2 * q : 3 * q].tolist()
        west_idx = t_sorted[3 * q :].tolist()
        if any(len(idx_list) < 3 for idx_list in [north_idx, south_idx, east_idx, west_idx]):
            return None

    def to_sorted_array(idx_list: list[int]) -> np.ndarray:
        xs = x_ann[idx_list]
        ys = y_ann[idx_list]
        rs = r_ann[idx_list]
        order = np.argsort(rs)
        return np.column_stack([xs[order], ys[order]])

    north = to_sorted_array(north_idx)
    south = to_sorted_array(south_idx)
    east = to_sorted_array(east_idx)
    west = to_sorted_array(west_idx)

    # Label points from branch point closest to X-point (fallback)
    def repr_point(b: np.ndarray) -> tuple[float, float]:
        R_b = Rx + b[:, 0] * grid_dR
        Z_b = Zx + b[:, 1] * grid_dZ
        d2 = (R_b - Rx) ** 2 + (Z_b - Zx) ** 2
        i = np.argmin(d2)
        return (float(R_b[i]), float(Z_b[i]))

    label_points = {
        "N": repr_point(north),
        "S": repr_point(south),
        "E": repr_point(east),
        "W": repr_point(west),
    }
    return (north, south, east, west), label_points


def _fit_connectors_spline(
    north: np.ndarray,
    south: np.ndarray,
    east: np.ndarray,
    west: np.ndarray,
    x_ann: np.ndarray,
    y_ann: np.ndarray,
    r_ann: np.ndarray,
    theta_ann: np.ndarray,
    weights: np.ndarray,
    r_in_cells: float,
    grid_dR: float,
    grid_dZ: float,
    Rx: float,
    Zx: float,
) -> tuple[list[np.ndarray] | None, float, float]:
    """Fit N-S and E-W connectors using parametric splines."""
    try:
        from scipy.interpolate import CubicSpline, UnivariateSpline
    except ImportError:
        return None, Rx, Zx

    def fit_branch_curve(branch: np.ndarray, n_sample: int = 50) -> np.ndarray | None:
        if branch.shape[0] < 4:
            return None
        s = np.arange(branch.shape[0], dtype=float)
        s_smooth = np.linspace(-0.5, branch.shape[0] - 0.5, n_sample)
        try:
            cs_x = CubicSpline(s, branch[:, 0])
            cs_y = CubicSpline(s, branch[:, 1])
        except Exception:
            return None
        x_s = cs_x(s_smooth)
        y_s = cs_y(s_smooth)
        return np.column_stack([x_s, y_s])

    ns_curve = _fit_pair_spline(north, south, CubicSpline)
    ew_curve = _fit_pair_spline(east, west, CubicSpline)

    if ns_curve is None or ew_curve is None:
        return None, Rx, Zx

    rx_ref, zx_ref = _intersection_ns_ew(ns_curve, ew_curve, grid_dR, grid_dZ, Rx, Zx)
    connectors = [ns_curve, ew_curve]
    return connectors, rx_ref, zx_ref


def _fit_connectors_gridded(
    north: np.ndarray,
    south: np.ndarray,
    east: np.ndarray,
    west: np.ndarray,
    r_in_cells: float,
    r_out_cells: float,
    grid_dR: float,
    grid_dZ: float,
    Rx: float,
    Zx: float,
    poly_order: int = 4,
) -> tuple[list[np.ndarray] | None, float, float, dict[str, np.ndarray] | None]:
    """Connect N-S and E-W using polynomial fit. Fit points in window, evaluate only in core."""
    def to_phys(b: np.ndarray) -> np.ndarray:
        R = Rx + b[:, 0] * grid_dR
        Z = Zx + b[:, 1] * grid_dZ
        return np.column_stack([R, Z])

    ns_phys = np.vstack([to_phys(north), to_phys(south)])
    ew_phys = np.vstack([to_phys(east), to_phys(west)])

    if ns_phys.shape[0] < 3 or ew_phys.shape[0] < 3:
        return None, Rx, Zx, None

    # Core window (the region we removed) - evaluate only here
    z_half = r_in_cells * grid_dZ
    r_half = r_in_cells * grid_dR
    Z_core_min, Z_core_max = Zx - z_half, Zx + z_half
    R_core_min, R_core_max = Rx - r_half, Rx + r_half

    # N-S: Use coordinate with more variation as independent variable to avoid vertical stacks.
    ns_z = ns_phys[:, 1]
    ns_r = ns_phys[:, 0]
    deg_ns = min(poly_order, len(ns_z) - 1, len(ns_r) - 1)
    deg_ns = max(1, deg_ns)
    if np.ptp(ns_z) >= np.ptp(ns_r):
        order_ns = np.argsort(ns_z)
        z_ns = ns_z[order_ns]
        r_ns = ns_r[order_ns]
        _, u = np.unique(z_ns, return_index=True)
        u = np.sort(u)
        z_ns, r_ns = z_ns[u], r_ns[u]
        if len(z_ns) < 2:
            return None, Rx, Zx, None
        try:
            coeff = np.polyfit(z_ns.astype(float), r_ns.astype(float), min(deg_ns, len(z_ns) - 1))
        except np.linalg.LinAlgError:
            coeff = np.polyfit(z_ns.astype(float), r_ns.astype(float), 1)

        def r_of_z(z):
            return np.polyval(coeff, np.asarray(z, dtype=float))

        def _ns_eval():
            z_s = np.linspace(Z_core_min, Z_core_max, 50)
            return np.column_stack([np.clip(r_of_z(z_s), R_core_min, R_core_max), z_s])
    else:
        order_ns = np.argsort(ns_r)
        r_ns = ns_r[order_ns]
        z_ns = ns_z[order_ns]
        _, u = np.unique(r_ns, return_index=True)
        u = np.sort(u)
        r_ns, z_ns = r_ns[u], z_ns[u]
        if len(r_ns) < 2:
            return None, Rx, Zx, None
        try:
            coeff = np.polyfit(r_ns.astype(float), z_ns.astype(float), min(deg_ns, len(r_ns) - 1))
        except np.linalg.LinAlgError:
            coeff = np.polyfit(r_ns.astype(float), z_ns.astype(float), 1)

        def z_of_r_ns(r):
            return np.polyval(coeff, np.asarray(r, dtype=float))

        try:
            inv_coeff = np.polyfit(z_ns.astype(float), r_ns.astype(float), min(deg_ns, len(z_ns) - 1))
        except np.linalg.LinAlgError:
            inv_coeff = np.polyfit(z_ns.astype(float), r_ns.astype(float), 1)

        def r_of_z(z):
            return np.polyval(inv_coeff, np.asarray(z, dtype=float))

        def _ns_eval():
            r_s = np.linspace(R_core_min, R_core_max, 50)
            return np.column_stack([r_s, np.clip(z_of_r_ns(r_s), Z_core_min, Z_core_max)])

    ew_r = ew_phys[:, 0]
    ew_z = ew_phys[:, 1]
    deg_ew = min(poly_order, len(ew_r) - 1, len(ew_z) - 1)
    deg_ew = max(1, deg_ew)
    if np.ptp(ew_r) >= np.ptp(ew_z):
        order_ew = np.argsort(ew_r)
        r_ew = ew_r[order_ew]
        z_ew = ew_z[order_ew]
        _, u = np.unique(r_ew, return_index=True)
        u = np.sort(u)
        r_ew, z_ew = r_ew[u], z_ew[u]
        if len(r_ew) < 2:
            return None, Rx, Zx, None
        try:
            coeff_ew = np.polyfit(r_ew.astype(float), z_ew.astype(float), deg_ew)
        except np.linalg.LinAlgError:
            coeff_ew = np.polyfit(r_ew.astype(float), z_ew.astype(float), 1)

        def z_of_r(r):
            return np.polyval(coeff_ew, np.asarray(r, dtype=float))

        def _ew_eval():
            r_s = np.linspace(R_core_min, R_core_max, 50)
            return np.column_stack([r_s, np.clip(z_of_r(r_s), Z_core_min, Z_core_max)])
    else:
        order_ew = np.argsort(ew_z)
        z_ew = ew_z[order_ew]
        r_ew = ew_r[order_ew]
        _, u = np.unique(z_ew, return_index=True)
        u = np.sort(u)
        z_ew, r_ew = z_ew[u], r_ew[u]
        if len(z_ew) < 2:
            return None, Rx, Zx, None
        try:
            coeff_ew = np.polyfit(z_ew.astype(float), r_ew.astype(float), deg_ew)
        except np.linalg.LinAlgError:
            coeff_ew = np.polyfit(z_ew.astype(float), r_ew.astype(float), 1)

        def r_of_z_ew(z):
            return np.polyval(coeff_ew, np.asarray(z, dtype=float))

        try:
            inv_coeff_ew = np.polyfit(r_ew.astype(float), z_ew.astype(float), deg_ew)
        except np.linalg.LinAlgError:
            inv_coeff_ew = np.polyfit(r_ew.astype(float), z_ew.astype(float), 1)

        def z_of_r(r):
            return np.polyval(inv_coeff_ew, np.asarray(r, dtype=float))

        def _ew_eval():
            z_s = np.linspace(Z_core_min, Z_core_max, 50)
            return np.column_stack([np.clip(r_of_z_ew(z_s), R_core_min, R_core_max), z_s])

    # Intersection of the two polynomials
    rx_ref, zx_ref = find_polynomial_intersection(r_of_z, z_of_r, Rx, Zx)

    # Evaluate only in the core window (using axis with more variation)
    ns_curve_phys = _ns_eval()
    ew_curve_phys = _ew_eval()

    connector_points_phys = {
        "ns": ns_curve_phys,
        "ew": ew_curve_phys,
    }
    if np.isfinite(rx_ref) and np.isfinite(zx_ref):
        connector_points_phys["intersection"] = np.array([rx_ref, zx_ref])

    # Convert to local coords for stitch
    ns_curve = np.column_stack(
        [(ns_curve_phys[:, 0] - rx_ref) / grid_dR, (ns_curve_phys[:, 1] - zx_ref) / grid_dZ]
    )
    ew_curve = np.column_stack(
        [(ew_curve_phys[:, 0] - rx_ref) / grid_dR, (ew_curve_phys[:, 1] - zx_ref) / grid_dZ]
    )

    return [ns_curve, ew_curve], rx_ref, zx_ref, connector_points_phys


def _fit_pair_spline(
    branch1: np.ndarray,
    branch2: np.ndarray,
    spline_cls: type,
) -> np.ndarray | None:
    """Fit a connector curve through branch1, origin, branch2 (all in local coords)."""
    if branch1.shape[0] < 3 or branch2.shape[0] < 3:
        return None
    r1 = np.sqrt(np.sum(branch1**2, axis=1))
    r2 = np.sqrt(np.sum(branch2**2, axis=1))
    o1 = np.argsort(r1)
    o2 = np.argsort(r2)
    b1 = branch1[o1]
    b2 = branch2[o2]
    path = np.vstack([b1[::-1], np.array([[0.0, 0.0]]), b2])
    if path.shape[0] < 4:
        return None
    try:
        t = np.arange(path.shape[0], dtype=float)
        cs_x = spline_cls(t, path[:, 0])
        cs_y = spline_cls(t, path[:, 1])
        t_smooth = np.linspace(0, path.shape[0] - 1, 80)
        curve = np.column_stack([cs_x(t_smooth), cs_y(t_smooth)])
        return curve
    except Exception:
        return None


def _intersection_ns_ew(
    ns_curve: np.ndarray,
    ew_curve: np.ndarray,
    grid_dR: float,
    grid_dZ: float,
    Rx: float,
    Zx: float,
) -> tuple[float, float]:
    """Find intersection of N-S and E-W curves (both pass through origin in local coords)."""
    r_ns = np.sqrt(ns_curve[:, 0] ** 2 + ns_curve[:, 1] ** 2)
    r_ew = np.sqrt(ew_curve[:, 0] ** 2 + ew_curve[:, 1] ** 2)
    i_ns = np.argmin(r_ns)
    i_ew = np.argmin(r_ew)
    x_local = 0.5 * (ns_curve[i_ns, 0] + ew_curve[i_ew, 0])
    y_local = 0.5 * (ns_curve[i_ns, 1] + ew_curve[i_ew, 1])
    return Rx + x_local * grid_dR, Zx + y_local * grid_dZ


def _fit_connectors_polyfit(
    north: np.ndarray,
    south: np.ndarray,
    east: np.ndarray,
    west: np.ndarray,
    x_ann: np.ndarray,
    y_ann: np.ndarray,
    r_ann: np.ndarray,
    theta_ann: np.ndarray,
    weights: np.ndarray,
    r_in_cells: float,
    grid_dR: float,
    grid_dZ: float,
    Rx: float,
    Zx: float,
) -> tuple[list[np.ndarray] | None, float, float]:
    """Fit N-S (x(y)) and E-W (y(x)) using polynomial order 3."""
    ns_x = np.concatenate([north[:, 0], south[:, 0]])
    ns_y = np.concatenate([north[:, 1], south[:, 1]])
    ew_x = np.concatenate([east[:, 0], west[:, 0]])
    ew_y = np.concatenate([east[:, 1], west[:, 1]])

    r_ns = np.sqrt(ns_x**2 + ns_y**2)
    r_ew = np.sqrt(ew_x**2 + ew_y**2)
    w_ns = np.exp(-((r_ns - r_in_cells) ** 2) / 4.5)
    w_ew = np.exp(-((r_ew - r_in_cells) ** 2) / 4.5)

    try:
        coeff_x_of_y = np.polyfit(ns_y, ns_x, 3, w=w_ns)
        coeff_y_of_x = np.polyfit(ew_x, ew_y, 3, w=w_ew)
    except np.linalg.LinAlgError:
        return None, Rx, Zx

    y_in = r_in_cells * 0.7
    x_in = r_in_cells * 0.7
    y_sample = np.linspace(-y_in, y_in, 30)
    x_sample = np.linspace(-x_in, x_in, 30)
    x_from_y = np.polyval(coeff_x_of_y, y_sample)
    y_from_x = np.polyval(coeff_y_of_x, x_sample)

    rx_local, zx_local = _poly_intersection(
        coeff_x_of_y, coeff_y_of_x,
        x_in, y_in,
    )
    rx_ref = Rx + rx_local * grid_dR
    zx_ref = Zx + zx_local * grid_dZ

    ns_curve = np.column_stack([x_from_y, y_sample])
    ew_curve = np.column_stack([x_sample, y_from_x])
    return [ns_curve, ew_curve], rx_ref, zx_ref


def _poly_intersection(
    coeff_x_of_y: np.ndarray,
    coeff_y_of_x: np.ndarray,
    x_max: float,
    y_max: float,
) -> tuple[float, float]:
    """Find intersection of x=p(y) and y=q(x) by fixed-point iteration."""
    rx, zx = 0.0, 0.0
    for _ in range(20):
        zx_new = np.polyval(coeff_y_of_x, rx)
        rx_new = np.polyval(coeff_x_of_y, zx_new)
        if abs(rx_new - rx) < 1e-10 and abs(zx_new - zx) < 1e-10:
            return rx_new, zx_new
        rx, zx = rx_new, zx_new
    return rx, zx


def _stitch_polyline(
    R_lcfs: np.ndarray,
    Z_lcfs: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    r: np.ndarray,
    core_mask: np.ndarray,
    blend_mask: np.ndarray,
    connectors: list[np.ndarray],
    Rx_ref: float,
    Zx_ref: float,
    r_in_cells: float,
    blend_width_cells: float,
    grid_dR: float,
    grid_dZ: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Replace core segment(s) with connector curves (NS and EW through X-point)."""
    n = len(R_lcfs)
    core_idx = np.where(core_mask)[0]
    if core_idx.size == 0:
        return R_lcfs, Z_lcfs

    ns_curve, ew_curve = connectors[0], connectors[1]
    ns_phys = np.column_stack([
        Rx_ref + ns_curve[:, 0] * grid_dR,
        Zx_ref + ns_curve[:, 1] * grid_dZ,
    ])
    ew_phys = np.column_stack([
        Rx_ref + ew_curve[:, 0] * grid_dR,
        Zx_ref + ew_curve[:, 1] * grid_dZ,
    ])

    segments = _contiguous_segments(core_idx, n)

    out_R: list[np.ndarray] = []
    out_Z: list[np.ndarray] = []
    last_end = 0

    for seg_start, seg_end in segments:
        out_R.append(R_lcfs[last_end:seg_start])
        out_Z.append(Z_lcfs[last_end:seg_start])

        i_before = (seg_start - 1) % n
        i_after = (seg_end + 1) % n
        pt_before = np.array([R_lcfs[i_before], Z_lcfs[i_before]])
        pt_after = np.array([R_lcfs[i_after], Z_lcfs[i_after]])

        theta_before = np.arctan2(pt_before[1] - Rx_ref, pt_before[0] - Rx_ref)
        theta_after = np.arctan2(pt_after[1] - Rx_ref, pt_after[0] - Rx_ref)

        def is_ns(t1: float, t2: float) -> bool:
            return (abs(t1 - np.pi / 2) < np.pi / 2 and abs(t2 + np.pi / 2) < np.pi / 2) or (
                abs(t1 + np.pi / 2) < np.pi / 2 and abs(t2 - np.pi / 2) < np.pi / 2
            )

        connector_pts = ns_phys if is_ns(theta_before, theta_after) else ew_phys
        out_R.append(connector_pts[:, 0])
        out_Z.append(connector_pts[:, 1])
        last_end = seg_end + 1

    out_R.append(R_lcfs[last_end:])
    out_Z.append(Z_lcfs[last_end:])

    R_patched = np.concatenate(out_R)
    Z_patched = np.concatenate(out_Z)

    closed = np.isclose(R_patched[0], R_patched[-1], atol=1e-6) and np.isclose(Z_patched[0], Z_patched[-1], atol=1e-6)
    if not closed and len(R_patched) > 1:
        R_patched = np.concatenate([R_patched, [R_patched[0]]])
        Z_patched = np.concatenate([Z_patched, [Z_patched[0]]])

    return R_patched, Z_patched


def _contiguous_segments(core_idx: np.ndarray, n: int) -> list[tuple[int, int]]:
    """Return list of (start, end) for contiguous core segments."""
    if core_idx.size == 0:
        return []
    segments: list[tuple[int, int]] = []
    start = int(core_idx[0])
    prev = start
    for i in range(1, core_idx.size):
        if core_idx[i] != prev + 1:
            segments.append((start, prev))
            start = int(core_idx[i])
        prev = int(core_idx[i])
    segments.append((start, prev))
    return segments


def _dedupe_connector(pts: np.ndarray, Rx: float, Zx: float) -> np.ndarray:
    """Order connector points around X-point and remove duplicates."""
    if pts.shape[0] < 3:
        return pts
    dx = pts[:, 0] - Rx
    dy = pts[:, 1] - Zx
    theta = np.arctan2(dy, dx)
    order = np.argsort(theta)
    return pts[order]


def _compute_metrics(
    R_patched: np.ndarray,
    Z_patched: np.ndarray,
    Rx_ref: float,
    Zx_ref: float,
    grid_dR: float,
    grid_dZ: float,
) -> dict[str, float]:
    """Compute diagnostic metrics."""
    d = np.sqrt((R_patched - Rx_ref) ** 2 + (Z_patched - Zx_ref) ** 2)
    dmin_to_x = float(np.min(d))
    closedness = float(np.sqrt((R_patched[0] - R_patched[-1]) ** 2 + (Z_patched[0] - Z_patched[-1]) ** 2))
    return {
        "dmin_to_x": dmin_to_x,
        "splice_tangent_jump": float("nan"),
        "closedness": closedness,
        "num_branches_found": 4,
    }
