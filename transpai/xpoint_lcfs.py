"""
Sub-grid X-point detection and LCFS extraction.

Mathematical formulation (2D axisymmetric):
  LCFS = closed contour in (R,Z) at ψ = ψ_X such that:
  1. Contains the magnetic axis (core)
  2. Is the iso-ψ surface passing through the X-point
  3. At the X-point (saddle), the two separatrix arms intersect

Methods:
  - trace_from_xpoint: Trace from X-point along level set ψ = ψ_X (gradient-perpendicular
    marching + Newton correction). Uses quadratic bootstrap near saddle. Falls back to
    levelset_projected if tracing fails.
  - levelset_projected: Contour at ψ_sep via matplotlib, then Newton projection onto
    level set for subgrid accuracy.
  - legacy: Matplotlib contour at ψ_sep.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.path import Path as MplPath


# --- Constants ---
DEFAULT_PATCH_SIZE = 5
MIN_PATCH_SIZE = 3
DEDUP_TOL_GRID = 1.5
PSI_EPS_FRACTION = 0.005
LCFS_PROJECTION_MAX_ITER = 3
LCFS_XPOINT_TOL_GRID = 1.0  # grid spacings; relaxed for double-null where contour may not pass through all X-points


def _gradient_at_nodes(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dpsi/dR and dpsi/dZ at grid nodes using central differences."""
    dpsi_dz, dpsi_dr = np.gradient(psirz, zgrid, rgrid)
    return dpsi_dr, dpsi_dz


def _find_saddle_candidates_sign_change(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
) -> list[tuple[int, int]]:
    """
    Find candidate cells where dpsi/dR and dpsi/dZ both change sign within the cell.
    Returns list of (zi, ri) for lower-left corner of each candidate cell.
    """
    dpsi_dr, dpsi_dz = _gradient_at_nodes(psirz, rgrid, zgrid)
    nz, nr = psirz.shape
    candidates: list[tuple[int, int]] = []
    for zi in range(nz - 1):
        for ri in range(nr - 1):
            if np.any(np.isnan(psirz[zi : zi + 2, ri : ri + 2])):
                continue
            dr_00 = dpsi_dr[zi, ri]
            dr_01 = dpsi_dr[zi, ri + 1]
            dr_10 = dpsi_dr[zi + 1, ri]
            dr_11 = dpsi_dr[zi + 1, ri + 1]
            dz_00 = dpsi_dz[zi, ri]
            dz_01 = dpsi_dz[zi, ri + 1]
            dz_10 = dpsi_dz[zi + 1, ri]
            dz_11 = dpsi_dz[zi + 1, ri + 1]
            dr_vals = [dr_00, dr_01, dr_10, dr_11]
            dz_vals = [dz_00, dz_01, dz_10, dz_11]
            dr_signs = [1 if v > 0 else (-1 if v < 0 else 0) for v in dr_vals]
            dz_signs = [1 if v > 0 else (-1 if v < 0 else 0) for v in dz_vals]
            dr_changes = len(set(s for s in dr_signs if s != 0)) > 1
            dz_changes = len(set(s for s in dz_signs if s != 0)) > 1
            if dr_changes and dz_changes:
                candidates.append((zi, ri))
    return candidates


def _quadratic_fit_saddle(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    zi: int,
    ri: int,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> dict[str, Any] | None:
    """
    Fit psi = a + b*x + c*y + d*x^2 + e*x*y + f*y^2 in local coords (x=R-Rc, y=Z-Zc).
    Solve for stationary point; accept if saddle (detH<0) and inside patch.
    Returns dict with r, z, psi, grad_norm, det, trace, rmse, cond, or None.
    """
    nz, nr = psirz.shape
    half = patch_size // 2
    z0 = max(0, min(zi - half, nz - patch_size))
    z1 = min(z0 + patch_size, nz)
    r0 = max(0, min(ri - half, nr - patch_size))
    r1 = min(r0 + patch_size, nr)
    if z1 - z0 < MIN_PATCH_SIZE or r1 - r0 < MIN_PATCH_SIZE:
        return None
    Rc = float(0.5 * (rgrid[r0] + rgrid[r1 - 1]))
    Zc = float(0.5 * (zgrid[z0] + zgrid[z1 - 1]))
    rr = rgrid[r0:r1]
    zz = zgrid[z0:z1]
    RR, ZZ = np.meshgrid(rr, zz)
    psi_flat = psirz[z0:z1, r0:r1].ravel()
    if np.any(np.isnan(psi_flat)):
        return None
    x = (RR - Rc).ravel()
    y = (ZZ - Zc).ravel()
    X = np.column_stack([
        np.ones_like(x),
        x,
        y,
        x * x,
        x * y,
        y * y,
    ])
    try:
        coeffs, residuals, rank, s = np.linalg.lstsq(X, psi_flat, rcond=None)
    except np.linalg.LinAlgError:
        return None
    a, b, c, d, e, f = coeffs
    detH = 4 * d * f - e * e
    traceH = 2 * d + 2 * f
    if detH >= 0:
        return None
    denom = 4 * d * f - e * e
    if abs(denom) < 1e-14:
        return None
    x_star = (e * c - 2 * f * b) / denom
    y_star = (e * b - 2 * d * c) / denom
    R_star = Rc + x_star
    Z_star = Zc + y_star
    r_min, r_max = float(rgrid[r0]), float(rgrid[r1 - 1])
    z_min, z_max = float(zgrid[z0]), float(zgrid[z1 - 1])
    dr_grid = float(np.median(np.diff(rgrid)))
    dz_grid = float(np.median(np.diff(zgrid)))
    margin = max(dr_grid, dz_grid) * 0.5
    if R_star < r_min - margin or R_star > r_max + margin:
        return None
    if Z_star < z_min - margin or Z_star > z_max + margin:
        return None
    psi_x = a + b * x_star + c * y_star + d * x_star**2 + e * x_star * y_star + f * y_star**2
    grad_x = b + 2 * d * x_star + e * y_star
    grad_y = c + e * x_star + 2 * f * y_star
    grad_norm = float(np.sqrt(grad_x**2 + grad_y**2))
    rmse = float(np.sqrt(residuals[0] / len(psi_flat))) if len(residuals) > 0 and residuals[0] > 0 else 0.0
    H = np.array([[2 * d, e], [e, 2 * f]])
    try:
        cond = float(np.linalg.cond(H))
    except Exception:
        cond = float("inf")
    return {
        "r": float(R_star),
        "z": float(Z_star),
        "psi": float(psi_x),
        "grad": grad_norm,
        "det": float(detH),
        "trace": float(traceH),
        "rmse": rmse,
        "cond": cond,
        "quad_coeffs": (float(a), float(b), float(c), float(d), float(e), float(f)),
        "quad_center": (float(Rc), float(Zc)),
    }


def sample_quadratic_level_set(
    xpoint: dict[str, Any],
    r_min: float,
    r_max: float,
    z_min: float,
    z_max: float,
    n_points: int = 32,
    p_start: tuple[float, float] | None = None,
    p_end: tuple[float, float] | None = None,
    n_per_branch: int = 16,
) -> np.ndarray | None:
    """
    Reconstruct the contour crossing through the X-point. Start at the X-point location,
    then sample new points along the conic in both directions (along each eigenvector).
    Produces a perfect intersection of two contours through the X-point.
    Returns: arc_in (toward p_start) + [X-point] + arc_out (toward p_end).
    """
    coeffs = xpoint.get("quad_coeffs")
    center = xpoint.get("quad_center")
    if coeffs is None or center is None:
        return None
    a, b, c, d, e, f = coeffs
    Rc, Zc = center
    psi_x = float(xpoint.get("psi", 0.0))
    rx, zx = float(xpoint["r"]), float(xpoint["z"])
    x_star = rx - Rc
    z_star = zx - Zc

    # Hessian at saddle: H = [[2d, e], [e, 2f]]
    H = np.array([[2 * d, e], [e, 2 * f]])
    try:
        eigvals, eigvecs = np.linalg.eigh(H)
    except np.linalg.LinAlgError:
        return None
    if eigvals[0] * eigvals[1] >= 0:
        return None
    v1, v2 = eigvecs[:, 0], eigvecs[:, 1]

    def march_from_xpoint(v_init: np.ndarray, sgn: float, n: int) -> np.ndarray:
        """Sample points along the conic starting FROM the X-point, going outward in direction sgn*v_init."""
        pts = []
        x, y = float(x_star), float(z_star)
        tx, ty = sgn * v_init[0], sgn * v_init[1]
        patch_size = min(r_max - r_min, z_max - z_min)
        step = 0.28 * patch_size / max(n, 1)
        for i in range(n):
            # Finer steps near X-point for smooth connection
            step_i = step * 0.4 if i < 6 else step
            x += tx * step_i
            y += ty * step_i
            for _ in range(12):
                psi_val = a + b * x + c * y + d * x**2 + e * x * y + f * y**2
                err = psi_val - psi_x
                if abs(err) < 1e-14:
                    break
                gx = b + 2 * d * x + e * y
                gy = c + e * x + 2 * f * y
                g2 = gx**2 + gy**2 + 1e-20
                x -= err * gx / g2
                y -= err * gy / g2
            r, z = Rc + x, Zc + y
            if not (r_min <= r <= r_max and z_min <= z <= z_max):
                break
            pts.append((r, z))
            gx = b + 2 * d * x + e * y
            gy = c + e * x + 2 * f * y
            tx, ty = -gy, gx
            norm = np.sqrt(tx**2 + ty**2) + 1e-20
            tx, ty = tx / norm, ty / norm
        return np.array(pts) if pts else np.empty((0, 2))

    # Sample in all 4 directions from X-point
    branch1_pos = march_from_xpoint(v1, 1.0, n_per_branch)
    branch1_neg = march_from_xpoint(v1, -1.0, n_per_branch)
    branch2_pos = march_from_xpoint(v2, 1.0, n_per_branch)
    branch2_neg = march_from_xpoint(v2, -1.0, n_per_branch)
    branches = [
        ("+v1", branch1_pos),
        ("-v1", branch1_neg),
        ("+v2", branch2_pos),
        ("-v2", branch2_neg),
    ]
    branches = [(n, b) for n, b in branches if b.shape[0] > 0]
    if len(branches) < 2:
        return None

    xpoint_pt = np.array([[rx, zx]])
    if p_start is not None and p_end is not None:
        ps, pe = np.array(p_start), np.array(p_end)
        def min_dist(b: np.ndarray, p: np.ndarray) -> float:
            return float(np.min(np.sum((b - p) ** 2, axis=1))) if b.shape[0] > 0 else float("inf")

        incoming = min(branches, key=lambda x: min_dist(x[1], ps))
        outgoing = min(branches, key=lambda x: min_dist(x[1], pe))
        if incoming == outgoing:
            outgoing = min((b for b in branches if b != incoming), key=lambda x: min_dist(x[1], pe))
        arc_in = incoming[1]
        arc_out = outgoing[1]
        # Order: arc_in goes from patch boundary toward X-point; arc_out from X-point toward patch boundary
        if np.sum((arc_in[-1] - xpoint_pt[0]) ** 2) > np.sum((arc_in[0] - xpoint_pt[0]) ** 2):
            arc_in = arc_in[::-1]
        if np.sum((arc_out[0] - xpoint_pt[0]) ** 2) > np.sum((arc_out[-1] - xpoint_pt[0]) ** 2):
            arc_out = arc_out[::-1]
        return np.vstack([arc_in, xpoint_pt, arc_out])
    return np.vstack([xpoint_pt] + [b for _, b in branches])


def get_saddle_principal_directions(xpoint: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Return the two asymptotic directions at the saddle (X-point).
    The level set psi=psi_x is a hyperbola; its asymptotes are the directions
    along which the two branches extend. These satisfy d*x^2 + e*x*y + f*y^2 = 0
    (the quadratic part of psi at the saddle). They are NOT necessarily perpendicular.
    Returns (v1, v2) as unit vectors in (R, Z), or None if not available.
    """
    coeffs = xpoint.get("quad_coeffs")
    if coeffs is None:
        return None
    a, b, c, d, e, f = coeffs
    disc = e**2 - 4 * d * f
    if disc <= 0:
        return None
    sqrt_disc = np.sqrt(disc)
    dirs = []
    if abs(f) > 1e-14:
        m1 = (-e + sqrt_disc) / (2 * f)
        m2 = (-e - sqrt_disc) / (2 * f)
        for m in (m1, m2):
            v = np.array([1.0, m], dtype=float)
            n = np.sqrt(np.sum(v**2)) + 1e-20
            dirs.append(v / n)
    elif abs(d) > 1e-14:
        t1 = (-e + sqrt_disc) / (2 * d)
        t2 = (-e - sqrt_disc) / (2 * d)
        for t in (t1, t2):
            v = np.array([t, 1.0], dtype=float)
            n = np.sqrt(np.sum(v**2)) + 1e-20
            dirs.append(v / n)
    else:
        return None
    if len(dirs) != 2:
        return None
    return dirs[0], dirs[1]


def sample_quadratic_branches(
    xpoint: dict[str, Any],
    r_min: float,
    r_max: float,
    z_min: float,
    z_max: float,
    n_per_branch: int = 24,
) -> list[np.ndarray] | None:
    """
    Sample the 4 branches of the separatrix at the X-point along the two
    asymptotic directions (both senses). The asymptotes are the directions
    where d*x^2 + e*x*y + f*y^2 = 0 - they match the trend of the contour.
    Returns list of 4 arrays (r, z) for plotting the X-shape.
    """
    coeffs = xpoint.get("quad_coeffs")
    center = xpoint.get("quad_center")
    if coeffs is None or center is None:
        return None
    dirs = get_saddle_principal_directions(xpoint)
    if dirs is None:
        return None
    v1, v2 = dirs[0], dirs[1]
    a, b, c, d, e, f = coeffs
    Rc, Zc = center
    psi_x = float(xpoint.get("psi", 0.0))
    rx, zx = float(xpoint["r"]), float(xpoint["z"])
    x_star, z_star = rx - Rc, zx - Zc

    def march(v_init: np.ndarray, sgn: float, n: int) -> np.ndarray:
        pts = []
        x, y = float(x_star), float(z_star)
        tx, ty = sgn * v_init[0], sgn * v_init[1]
        patch_size = min(r_max - r_min, z_max - z_min)
        step = 0.28 * patch_size / max(n, 1)
        for i in range(n):
            step_i = step * 0.4 if i < 6 else step
            x += tx * step_i
            y += ty * step_i
            for _ in range(12):
                psi_val = a + b * x + c * y + d * x**2 + e * x * y + f * y**2
                err = psi_val - psi_x
                if abs(err) < 1e-14:
                    break
                gx = b + 2 * d * x + e * y
                gy = c + e * x + 2 * f * y
                g2 = gx**2 + gy**2 + 1e-20
                x -= err * gx / g2
                y -= err * gy / g2
            r, z = Rc + x, Zc + y
            if not (r_min <= r <= r_max and z_min <= z <= z_max):
                break
            pts.append((r, z))
            gx = b + 2 * d * x + e * y
            gy = c + e * x + 2 * f * y
            tx, ty = -gy, gx
            norm = np.sqrt(tx**2 + ty**2) + 1e-20
            tx, ty = tx / norm, ty / norm
        return np.array(pts) if pts else np.empty((0, 2))

    b1p = march(v1, 1.0, n_per_branch)
    b1n = march(v1, -1.0, n_per_branch)
    b2p = march(v2, 1.0, n_per_branch)
    b2n = march(v2, -1.0, n_per_branch)
    branches = []
    xpt = np.array([[rx, zx]])
    for arr in [b1p, b1n, b2p, b2n]:
        if arr.shape[0] > 0:
            branches.append(np.vstack([xpt, arr]))
    return branches if len(branches) >= 2 else None


def _deduplicate_saddles(
    saddles: list[dict[str, Any]],
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    tol_grid: float = DEDUP_TOL_GRID,
) -> list[dict[str, Any]]:
    """Cluster saddles within tol_grid; keep best by (grad + rmse) score."""
    if not saddles:
        return []
    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    tol = tol_grid * max(dr, dz)
    used = [False] * len(saddles)
    result: list[dict[str, Any]] = []
    for i, s in enumerate(saddles):
        if used[i]:
            continue
        cluster = [s]
        used[i] = True
        for j, t in enumerate(saddles):
            if used[j]:
                continue
            dist = np.sqrt((s["r"] - t["r"]) ** 2 + (s["z"] - t["z"]) ** 2)
            if dist <= tol:
                cluster.append(t)
                used[j] = True
        best = min(cluster, key=lambda x: x["grad"] + 10.0 * x.get("rmse", 0))
        result.append(best)
    return result


def _select_physical_xpoints(
    saddles: list[dict[str, Any]],
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    axis_r: float,
    axis_z: float,
    psi_eps_frac: float = PSI_EPS_FRACTION,
) -> list[dict[str, Any]]:
    """
    Select saddles that define separatrix around axis: closed contour at psi_sep - eps
    contains axis; at psi_sep + eps it does not (or similar topology).
    """
    if not saddles:
        return []
    psi_min = float(np.nanmin(psirz))
    psi_max = float(np.nanmax(psirz))
    psi_range = psi_max - psi_min
    eps = max(psi_range * psi_eps_frac, 1e-8)
    psi_axis = _bilinear_interpolate(psirz, rgrid, zgrid, axis_r, axis_z)
    if psi_axis is None:
        return saddles
    selected: list[dict[str, Any]] = []
    for s in saddles:
        psi_sep = s["psi"]
        if psi_axis < psi_sep:
            level_in = psi_sep - eps
            level_out = psi_sep + eps
        else:
            level_in = psi_sep + eps
            level_out = psi_sep - eps
        contour_in = _contour_at_level(psirz, rgrid, zgrid, level_in)
        contour_out = _contour_at_level(psirz, rgrid, zgrid, level_out)
        closed_in = _closed_contour_containing_axis(contour_in, axis_r, axis_z)
        closed_out = _closed_contour_containing_axis(contour_out, axis_r, axis_z)
        if closed_in is not None and closed_out is None:
            selected.append(s)
        elif closed_in is not None and closed_out is not None:
            poly_in = MplPath(closed_in)
            poly_out = MplPath(closed_out)
            if poly_in.contains_point((axis_r, axis_z)) and not poly_out.contains_point((axis_r, axis_z)):
                selected.append(s)
    return selected if selected else saddles


def _bilinear_interpolate(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    r: float,
    z: float,
) -> float | None:
    if r < rgrid.min() or r > rgrid.max() or z < zgrid.min() or z > zgrid.max():
        return None
    ri = np.searchsorted(rgrid, r)
    zi = np.searchsorted(zgrid, z)
    ri = min(max(ri, 1), len(rgrid) - 1)
    zi = min(max(zi, 1), len(zgrid) - 1)
    r1, r2 = rgrid[ri - 1], rgrid[ri]
    z1, z2 = zgrid[zi - 1], zgrid[zi]
    q11 = psirz[zi - 1, ri - 1]
    q21 = psirz[zi - 1, ri]
    q12 = psirz[zi, ri - 1]
    q22 = psirz[zi, ri]
    t = (r - r1) / (r2 - r1) if r2 != r1 else 0.0
    u = (z - z1) / (z2 - z1) if z2 != z1 else 0.0
    return float((1 - t) * (1 - u) * q11 + t * (1 - u) * q21 + (1 - t) * u * q12 + t * u * q22)


def _gradient_interpolate(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    r: float,
    z: float,
) -> tuple[float, float] | None:
    dpsi_dr, dpsi_dz = np.gradient(psirz, zgrid, rgrid)
    if r < rgrid.min() or r > rgrid.max() or z < zgrid.min() or z > zgrid.max():
        return None
    ri = np.searchsorted(rgrid, r)
    zi = np.searchsorted(zgrid, z)
    ri = min(max(ri, 1), len(rgrid) - 1)
    zi = min(max(zi, 1), len(zgrid) - 1)
    r1, r2 = rgrid[ri - 1], rgrid[ri]
    z1, z2 = zgrid[zi - 1], zgrid[zi]
    t = (r - r1) / (r2 - r1) if r2 != r1 else 0.0
    u = (z - z1) / (z2 - z1) if z2 != z1 else 0.0
    g_r = (1 - t) * (1 - u) * dpsi_dr[zi - 1, ri - 1] + t * (1 - u) * dpsi_dr[zi - 1, ri]
    g_r += (1 - t) * u * dpsi_dr[zi, ri - 1] + t * u * dpsi_dr[zi, ri]
    g_z = (1 - t) * (1 - u) * dpsi_dz[zi - 1, ri - 1] + t * (1 - u) * dpsi_dz[zi - 1, ri]
    g_z += (1 - t) * u * dpsi_dz[zi, ri - 1] + t * u * dpsi_dz[zi, ri]
    return (float(g_r), float(g_z))


def _contour_at_level(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    level: float,
) -> list[np.ndarray]:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    try:
        rr, zz = np.meshgrid(rgrid, zgrid)
        cs = ax.contour(rr, zz, psirz, levels=[level])
        segs = cs.allsegs[0] if cs.allsegs else []
        return [s for s in segs if s.size > 0]
    finally:
        plt.close(fig)


def _closed_contour_containing_axis(
    paths: list[np.ndarray],
    axis_r: float,
    axis_z: float,
    atol: float = 1e-3,
) -> np.ndarray | None:
    for p in paths:
        if p.shape[0] < 5:
            continue
        if not np.allclose(p[0], p[-1], atol=atol):
            continue
        poly = MplPath(p)
        if poly.contains_point((axis_r, axis_z)):
            return p
    return None


def estimate_psi_sep_from_xpoints(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    xpoints: list[dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    """
    Estimate psi_sep from the actual psi map at refined X-point locations.

    The quadratic fit gives (R*, Z*) but its psi may differ from the grid's
    interpolated value. Contour extraction uses the grid, so we use bilinear
    interpolation of psirz at each (R*, Z*) to get psi_sep consistent with
    the contour algorithm. Returns (psi_sep, xpoints_with_updated_psi).
    """
    if not xpoints:
        return 0.0, []
    updated: list[dict[str, Any]] = []
    psi_vals: list[float] = []
    for xp in xpoints:
        r, z = xp["r"], xp["z"]
        psi_at = _bilinear_interpolate(psirz, rgrid, zgrid, r, z)
        if psi_at is not None:
            psi_vals.append(psi_at)
            updated.append({**xp, "psi": float(psi_at)})
        else:
            updated.append(xp)
    if not psi_vals:
        return float(np.mean([xp.get("psi", 0) for xp in xpoints if "psi" in xp] or [0])), xpoints
    psi_sep = float(np.median(psi_vals))
    return psi_sep, updated


def _refine_xpoint_from_asymptotes(
    xpoint: dict[str, Any],
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    min_dist_grid: float = 2.0,
    max_refine_grid: float = 5.0,
) -> tuple[float, float] | None:
    """
    Refine X-point location by fitting asymptotes to the separatrix contour far from the X-point.

    The contour at psi_x asymptotically approaches straight lines. Points sufficiently far
    from the X-point lie on these asymptotes. Fit lines to far contour points and take
    their intersection as the refined X-point.
    """
    rx, zx = float(xpoint["r"]), float(xpoint["z"])
    psi_x = float(xpoint.get("psi", 0.0))
    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    min_dist = min_dist_grid * max(dr, dz)
    max_refine = max_refine_grid * max(dr, dz)

    segments = _contour_at_level(psirz, rgrid, zgrid, psi_x)
    if not segments:
        return None

    # Keep points far from X-point on each segment
    far_points: list[np.ndarray] = []
    for seg in segments:
        if seg.shape[0] < 5:
            continue
        dists = np.sqrt((seg[:, 0] - rx) ** 2 + (seg[:, 1] - zx) ** 2)
        mask = dists >= min_dist
        pts = seg[mask]
        if pts.shape[0] >= 3:
            far_points.append(pts)

    if len(far_points) < 2:
        return None

    # Fit line to each group: z = a*r + b (use r = a*z + b if slope is steep)
    lines: list[tuple[float, float, bool]] = []  # (a, b, use_r_as_indep)
    for pts in far_points[:2]:
        r, z = pts[:, 0], pts[:, 1]
        span_r, span_z = np.ptp(r), np.ptp(z)
        if span_r < 1e-12 and span_z < 1e-12:
            continue
        if span_r >= span_z:
            X = np.column_stack([r, np.ones_like(r)])
            try:
                coeffs, *_ = np.linalg.lstsq(X, z, rcond=None)
                a, b = float(coeffs[0]), float(coeffs[1])
                lines.append((a, b, False))
            except np.linalg.LinAlgError:
                continue
        else:
            X = np.column_stack([z, np.ones_like(z)])
            try:
                coeffs, *_ = np.linalg.lstsq(X, r, rcond=None)
                a, b = float(coeffs[0]), float(coeffs[1])
                lines.append((a, b, True))
            except np.linalg.LinAlgError:
                continue

    if len(lines) != 2:
        return None

    (a1, b1, use_r1), (a2, b2, use_r2) = lines
    if not use_r1 and not use_r2:
        if abs(a1 - a2) < 1e-10:
            return None
        r_intersect = (b2 - b1) / (a1 - a2)
        z_intersect = a1 * r_intersect + b1
    elif use_r1 and use_r2:
        if abs(a1 - a2) < 1e-10:
            return None
        z_intersect = (b2 - b1) / (a1 - a2)
        r_intersect = a1 * z_intersect + b1
    else:
        if use_r1:
            ar, br = a1, b1
            az, bz = a2, b2
        else:
            ar, br = a2, b2
            az, bz = a1, b1
        denom = 1.0 - ar * az
        if abs(denom) < 1e-10:
            return None
        r_intersect = (br + ar * bz) / denom
        z_intersect = az * r_intersect + bz

    # Validate: refined point should be close to original
    dist = np.sqrt((r_intersect - rx) ** 2 + (z_intersect - zx) ** 2)
    if dist > max_refine:
        return None
    if r_intersect < rgrid.min() or r_intersect > rgrid.max():
        return None
    if z_intersect < zgrid.min() or z_intersect > zgrid.max():
        return None
    return (float(r_intersect), float(z_intersect))


def find_xpoints_subgrid_quadratic(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    axis_r: float | None = None,
    axis_z: float | None = None,
    patch_size: int = DEFAULT_PATCH_SIZE,
    dedup_tol_grid: float = DEDUP_TOL_GRID,
    select_physical: bool = True,
    refine_from_asymptotes: bool = True,
) -> list[dict[str, Any]]:
    """
    Find X-points using sub-grid quadratic fit.

    When refine_from_asymptotes is True, refines each X-point by fitting asymptotes
    to the separatrix contour far from the X-point and taking their intersection.

    Returns list of dicts with keys: r, z, psi, grad, det, trace, rmse, cond.
    """
    candidates = _find_saddle_candidates_sign_change(psirz, rgrid, zgrid)
    saddles: list[dict[str, Any]] = []
    for zi, ri in candidates:
        s = _quadratic_fit_saddle(psirz, rgrid, zgrid, zi, ri, patch_size)
        if s is not None:
            saddles.append(s)
    saddles = _deduplicate_saddles(saddles, rgrid, zgrid, dedup_tol_grid)
    if select_physical and axis_r is not None and axis_z is not None:
        saddles = _select_physical_xpoints(saddles, psirz, rgrid, zgrid, axis_r, axis_z)

    if refine_from_asymptotes and saddles:
        refined: list[dict[str, Any]] = []
        for xp in saddles:
            xp_copy = dict(xp)
            result = _refine_xpoint_from_asymptotes(xp, psirz, rgrid, zgrid)
            if result is not None:
                r_new, z_new = result
                xp_copy["r"] = r_new
                xp_copy["z"] = z_new
            refined.append(xp_copy)
        saddles = refined

    return saddles


# --- X-point-anchored LCFS tracing ---

TRACE_STEP_FRAC = 0.2  # step size as fraction of grid spacing
TRACE_NEWTON_ITER = 12
TRACE_CLOSE_TOL_GRID = 2.0  # consider closed when within this many grid spacings of start


def _march_along_level_set(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    r: float,
    z: float,
    psi_target: float,
    tangent: tuple[float, float],
    step_scale: float = 1.0,
) -> tuple[float, float] | None:
    """
    Take one step along the level set ψ = psi_target from (r,z) in direction tangent.
    Uses gradient-perpendicular marching + Newton correction.
    Returns (r_new, z_new) or None if out of bounds.
    """
    grad = _gradient_interpolate(psirz, rgrid, zgrid, r, z)
    if grad is None:
        return None
    g_r, g_z = grad
    g2 = g_r**2 + g_z**2
    if g2 < 1e-20:
        return None
    # Tangent perpendicular to gradient: t = (g_z, -g_r) / |grad| (or - for opposite)
    tx, ty = tangent[0], tangent[1]
    # Align tangent with level set: t should be perpendicular to grad
    # Project tangent onto (g_z, -g_r) and normalize
    t_perp_r = g_z
    t_perp_z = -g_r
    dot = tx * t_perp_r + ty * t_perp_z
    if dot < 0:
        t_perp_r, t_perp_z = -t_perp_r, -t_perp_z
    norm = np.sqrt(t_perp_r**2 + t_perp_z**2) + 1e-20
    t_perp_r /= norm
    t_perp_z /= norm
    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    step = step_scale * TRACE_STEP_FRAC * min(dr, dz)
    r_new = r + step * t_perp_r
    z_new = z + step * t_perp_z
    # Newton correction to stay on ψ = psi_target
    for _ in range(TRACE_NEWTON_ITER):
        psi_val = _bilinear_interpolate(psirz, rgrid, zgrid, r_new, z_new)
        if psi_val is None:
            return None
        err = psi_val - psi_target
        if abs(err) < 1e-12:
            break
        grad_new = _gradient_interpolate(psirz, rgrid, zgrid, r_new, z_new)
        if grad_new is None:
            return None
        g_r, g_z = grad_new
        g2 = g_r**2 + g_z**2 + 1e-20
        r_new -= err * g_r / g2
        z_new -= err * g_z / g2
    if r_new < rgrid.min() or r_new > rgrid.max() or z_new < zgrid.min() or z_new > zgrid.max():
        return None
    return (float(r_new), float(z_new))


def trace_lcfs_from_xpoint(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    xpoint: dict[str, Any],
    axis_r: float,
    axis_z: float,
    max_points: int = 2000,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Trace the LCFS as the closed contour at ψ = ψ_X (psi at X-point) that contains
    the magnetic axis. Uses the X-point as anchor: the contour is the iso-ψ surface
    passing through the X-point; at the saddle the two separatrix arms intersect.

    Algorithm:
    1. ψ_X = ψ at X-point (from subgrid quadratic)
    2. Near X-point: use quadratic reconstruction (Hessian eigenvectors)
    3. Away from X-point: march along level set (perpendicular to ∇ψ) with Newton correction
    4. Trace until contour closes (returns to X-point)

    Returns (r, z) arrays for the closed contour, or None if tracing fails.
    """
    psi_x = float(xpoint.get("psi", 0.0))
    rx, zx = float(xpoint["r"]), float(xpoint["z"])
    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    close_tol = TRACE_CLOSE_TOL_GRID * max(dr, dz)
    step_scale = 1.0

    coeffs = xpoint.get("quad_coeffs")
    center = xpoint.get("quad_center")
    r_min, r_max = float(rgrid.min()), float(rgrid.max())
    z_min, z_max = float(zgrid.min()), float(zgrid.max())
    patch_size = 0.15 * min(r_max - r_min, z_max - z_min)

    # Get initial tangent: try toward axis first, then all saddle eigenvectors
    toward_axis_r = axis_r - rx
    toward_axis_z = axis_z - zx
    norm_ax = np.sqrt(toward_axis_r**2 + toward_axis_z**2) + 1e-20
    toward_axis = (toward_axis_r / norm_ax, toward_axis_z / norm_ax)
    init_candidates = [toward_axis, (-toward_axis[0], -toward_axis[1])]
    if coeffs is not None and center is not None:
        a, b, c, d, e, f = coeffs
        H = np.array([[2 * d, e], [e, 2 * f]])
        try:
            eigvals, eigvecs = np.linalg.eigh(H)
            if eigvals[0] * eigvals[1] < 0:
                v1, v2 = eigvecs[:, 0], eigvecs[:, 1]
                init_candidates.extend([
                    (float(v1[0]), float(v1[1])),
                    (float(-v1[0]), float(-v1[1])),
                    (float(v2[0]), float(v2[1])),
                    (float(-v2[0]), float(-v2[1])),
                ])
        except np.linalg.LinAlgError:
            pass

    for init_tangent in init_candidates:
        path = _trace_one_loop(
            psirz, rgrid, zgrid, rx, zx, psi_x, init_tangent, close_tol, max_points,
            xpoint=xpoint,
        )
        if path is not None and len(path) >= 10:
            r_arr = np.array([p[0] for p in path])
            z_arr = np.array([p[1] for p in path])
            poly = MplPath(np.column_stack([r_arr, z_arr]))
            if poly.contains_point((axis_r, axis_z)):
                return r_arr, z_arr
    return None


def _bootstrap_from_quadratic(
    xpoint: dict[str, Any],
    direction: tuple[float, float],
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    n_steps: int = 8,
) -> np.ndarray | None:
    """Take n_steps along the quadratic level set in the given direction from the X-point."""
    coeffs = xpoint.get("quad_coeffs")
    center = xpoint.get("quad_center")
    if coeffs is None or center is None:
        return None
    a, b, c, d, e, f = coeffs
    Rc, Zc = center
    psi_x = float(xpoint.get("psi", 0.0))
    rx, zx = float(xpoint["r"]), float(xpoint["z"])
    x_star, z_star = rx - Rc, zx - Zc
    dx, dz = direction[0], direction[1]
    r_min, r_max = float(rgrid.min()), float(rgrid.max())
    z_min, z_max = float(zgrid.min()), float(zgrid.max())
    pts = []
    x, y = float(x_star), float(z_star)
    for _ in range(n_steps):
        step = 0.02 * min(r_max - r_min, z_max - z_min)
        x += dx * step
        y += dz * step
        for _ in range(12):
            psi_val = a + b * x + c * y + d * x**2 + e * x * y + f * y**2
            err = psi_val - psi_x
            if abs(err) < 1e-14:
                break
            gx = b + 2 * d * x + e * y
            gy = c + e * x + 2 * f * y
            g2 = gx**2 + gy**2 + 1e-20
            x -= err * gx / g2
            y -= err * gy / g2
        r, z = Rc + x, Zc + y
        if not (r_min <= r <= r_max and z_min <= z <= z_max):
            break
        pts.append([r, z])
        gx = b + 2 * d * x + e * y
        gy = c + e * x + 2 * f * y
        dx, dz = -gy, gx
        norm = np.sqrt(dx**2 + dz**2) + 1e-20
        dx, dz = dx / norm, dz / norm
    return np.array(pts) if pts else None


def _trace_one_loop(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    rx: float,
    zx: float,
    psi_x: float,
    init_tangent: tuple[float, float],
    close_tol: float,
    max_points: int,
    step_scale: float = 1.0,
    xpoint: dict[str, Any] | None = None,
) -> list[tuple[float, float]] | None:
    path: list[tuple[float, float]] = [(rx, zx)]
    tangent = init_tangent
    # Bootstrap: use quadratic for first steps if available, to get onto correct branch
    if xpoint is not None and xpoint.get("quad_coeffs") is not None:
        bootstrap = _bootstrap_from_quadratic(xpoint, init_tangent, rgrid, zgrid)
        if bootstrap is not None and len(bootstrap) > 1:
            path = [(rx, zx)] + [(float(p[0]), float(p[1])) for p in bootstrap]
            if len(path) > 1:
                dr = path[-1][0] - path[-2][0]
                dz = path[-1][1] - path[-2][1]
                norm = np.sqrt(dr**2 + dz**2) + 1e-20
                tangent = (dr / norm, dz / norm)
    for _ in range(max_points - len(path)):
        next_pt = _march_along_level_set(
            psirz, rgrid, zgrid, path[-1][0], path[-1][1], psi_x, tangent, step_scale
        )
        if next_pt is None:
            break
        path.append(next_pt)
        # Update tangent: perpendicular to grad, choose direction that continues forward
        grad = _gradient_interpolate(psirz, rgrid, zgrid, next_pt[0], next_pt[1])
        if grad is not None:
            g_r, g_z = grad
            t_cand = (g_z, -g_r)
            # Keep same sense: tangent should point in direction we're moving
            dr = next_pt[0] - path[-2][0]
            dz = next_pt[1] - path[-2][1]
            if dr * t_cand[0] + dz * t_cand[1] < 0:
                t_cand = (-t_cand[0], -t_cand[1])
            norm = np.sqrt(t_cand[0] ** 2 + t_cand[1] ** 2) + 1e-20
            tangent = (t_cand[0] / norm, t_cand[1] / norm)
        # Check if we've closed the contour
        dist_to_start = np.sqrt((next_pt[0] - rx) ** 2 + (next_pt[1] - zx) ** 2)
        if len(path) > 50 and dist_to_start < close_tol:
            path.append((rx, zx))
            return path

    if len(path) < 10:
        return None
    path.append((rx, zx))
    return path


def extract_lcfs_levelset_projected(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    psi_sep: float,
    xpoints: list[dict[str, float]],
    axis_r: float,
    axis_z: float,
    max_iter: int = LCFS_PROJECTION_MAX_ITER,
    xpoint_tol_grid: float = LCFS_XPOINT_TOL_GRID,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Extract LCFS at psi_sep by contour + Newton projection onto level set.
    Ensures LCFS passes within xpoint_tol_grid of each X-point.
    Returns (r, z) or None if fallback needed.
    """
    paths = _contour_at_level(psirz, rgrid, zgrid, psi_sep)
    closed = _closed_contour_containing_axis(paths, axis_r, axis_z)
    if closed is None:
        closed = max(paths, key=lambda p: p.shape[0]) if paths else None
    if closed is None or closed.shape[0] < 5:
        return None
    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    tol = xpoint_tol_grid * max(dr, dz)
    path = np.array(closed, dtype=float)
    for _ in range(max_iter):
        max_err = 0.0
        for i in range(len(path)):
            r, z = path[i, 0], path[i, 1]
            psi_val = _bilinear_interpolate(psirz, rgrid, zgrid, r, z)
            if psi_val is None:
                continue
            delta = psi_val - psi_sep
            max_err = max(max_err, abs(delta))
            grad = _gradient_interpolate(psirz, rgrid, zgrid, r, z)
            if grad is None:
                continue
            g_r, g_z = grad
            g2 = g_r**2 + g_z**2
            if g2 < 1e-16:
                continue
            path[i, 0] -= delta * g_r / g2
            path[i, 1] -= delta * g_z / g2
        if max_err < 1e-10:
            break
    for xpt in xpoints:
        rx, zx = xpt["r"], xpt["z"]
        dists = np.sqrt((path[:, 0] - rx) ** 2 + (path[:, 1] - zx) ** 2)
        if np.min(dists) > tol:
            return None
    return path[:, 0], path[:, 1]
