"""Equilibrium extraction and visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import os
import shutil
import subprocess
import re

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import animation
from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.path import Path as MplPath
from matplotlib import patheffects


def extract_equilibrium_from_cdf(cdf_file: str, time_index: int = 0) -> dict[str, Any]:
    """
    Extract equilibrium data from a TRANSP CDF file at a specific time index.
    """
    import netCDF4

    nc = netCDF4.Dataset(cdf_file, "r")

    eq_data: dict[str, Any] = {}

    time_var = "TIME" if "TIME" in nc.variables else "TIME3" if "TIME3" in nc.variables else None
    if time_var:
        time_len = len(nc.variables[time_var])
        idx = min(max(time_index, 0), time_len - 1)
        eq_data["time"] = float(nc.variables[time_var][idx])
    else:
        idx = time_index
        eq_data["time"] = None
    eq_data["time_index"] = idx

    if "GSERROR" in nc.variables:
        gserror_var = nc.variables["GSERROR"]
        if len(gserror_var.shape) == 0:
            eq_data["gserror"] = float(gserror_var[:])
        else:
            eq_data["gserror"] = float(gserror_var[idx])
    else:
        eq_data["gserror"] = None

    if "RLIM" in nc.variables and "YLIM" in nc.variables:
        rlim = nc.variables["RLIM"]
        ylim = nc.variables["YLIM"]
        if rlim.ndim >= 2 and ylim.ndim >= 2:
            eq_data["wall_r"] = np.array(rlim[idx, :]) * 0.01
            eq_data["wall_z"] = np.array(ylim[idx, :]) * 0.01
        else:
            eq_data["wall_r"] = np.array(rlim[:]) * 0.01
            eq_data["wall_z"] = np.array(ylim[:]) * 0.01
    else:
        eq_data["wall_r"] = None
        eq_data["wall_z"] = None

    if "RGRID" in nc.variables:
        rgrid = nc.variables["RGRID"][idx, :]
        eq_data["rgrid"] = np.array(rgrid) * 0.01
        eq_data["nr"] = len(rgrid)
    else:
        eq_data["rgrid"] = None
        eq_data["nr"] = 0

    if "ZGRID" in nc.variables:
        zgrid = nc.variables["ZGRID"][idx, :]
        eq_data["zgrid"] = np.array(zgrid) * 0.01
        eq_data["nz"] = len(zgrid)
    else:
        eq_data["zgrid"] = None
        eq_data["nz"] = 0

    if "PSIRZ" in nc.variables:
        psirz_var = nc.variables["PSIRZ"]
        if psirz_var.ndim == 3:
            psirz = psirz_var[idx, :, :]
            eq_data["psirz"] = np.array(psirz)
            eq_data["nz"], eq_data["nr"] = psirz.shape
        else:
            psirz = psirz_var[idx, :]
            if eq_data["nr"] > 0 and eq_data["nz"] > 0:
                eq_data["psirz"] = np.array(psirz).reshape((eq_data["nz"], eq_data["nr"]))
            else:
                total_points = len(psirz)
                if total_points == 16641:
                    eq_data["nr"] = 129
                    eq_data["nz"] = 129
                    eq_data["psirz"] = np.array(psirz).reshape((129, 129))
                else:
                    eq_data["psirz"] = np.array(psirz)
    else:
        eq_data["psirz"] = None

    param_names = {
        "rmag": ["RMAGX", "RAXISEQ", "R0"],
        "zmag": ["ZMAGX", "YAXISEQ", "Z0"],
        "rcentr": ["RCENTR", "R0", "R0NET"],
        "bcentr": ["BCENTR", "BT", "B0", "B0NET"],
        "psimag": ["PSIMAG", "PSI0"],
        "psilim": ["PSILIM"],
        "ip": ["PCUR", "PCUREQ", "IP", "IPXVS"],
        "q0": ["Q0"],
        "q95": ["Q95"],
        # Beta parameters (Stefan's focus)
        "betan": ["BETAN"],
        "betap": ["BETAP"],
        # Inductance
        "li": ["LI"],
        # Power parameters
        "pinj": ["PINJ"],
        "pnbi": ["PNBI"],
        "prf": ["PRF"],
        # Density and temperature
        "ne_avg": ["NE", "NE_FSA", "NEAVG", "NER"],
        "te_avg": ["TE", "TE_FSA", "TEAVG", "TER"],
        # Geometry
        "volume": ["VOLUME"],
        "area": ["AREA"],
        # Stored energy
        "stored_energy": ["WMHD", "WTH"],
        # Neutron emission
        "neutron_rate": ["SN", "SNTOT"],
    }

    for key, var_names in param_names.items():
        for var_name in var_names:
            if var_name in nc.variables:
                var = nc.variables[var_name]
                if len(var.shape) == 0:
                    eq_data[key] = float(var[:])
                    break
                if len(var.shape) == 1:
                    eq_data[key] = float(var[idx])
                    break
        if key not in eq_data:
            eq_data[key] = None

    for key in ("rmag", "zmag", "rcentr"):
        if eq_data.get(key) is not None:
            eq_data[key] = float(eq_data[key]) * 0.01

    # TRANSP: PCUR/PCUREQ are in Amperes; IPXVS is in MA. Convert MA to A when needed.
    ip_val = eq_data.get("ip")
    if ip_val is not None:
        if abs(ip_val) < 1e4:
            eq_data["ip"] = float(ip_val) * 1e6

    # TRANSP: bcentr from FBX if missing (F = R*B_phi on flux surfaces)
    if (eq_data.get("bcentr") is None or eq_data.get("bcentr") == 0) and "FBX" in nc.variables and "RMAJM" in nc.variables:
        raxis_cm = float(nc.variables["RAXISEQ"][idx]) if "RAXISEQ" in nc.variables else 100.0
        rmajm = np.array(nc.variables["RMAJM"][idx, :])
        fbx = np.array(nc.variables["FBX"][idx, :])
        idx_axis = int(np.argmin(np.abs(rmajm - raxis_cm)))
        if rmajm[idx_axis] > 0:
            eq_data["bcentr"] = float(fbx[idx_axis] / (rmajm[idx_axis] * 0.01))

    boundary_r = None
    boundary_z = None
    if "RBOUN" in nc.variables and "ZBOUN" in nc.variables:
        boundary_r = np.array(nc.variables["RBOUN"][idx, :]) * 0.01
        boundary_z = np.array(nc.variables["ZBOUN"][idx, :]) * 0.01
    elif "RZON" in nc.variables and "ZZON" in nc.variables:
        boundary_r = np.array(nc.variables["RZON"][idx, :]) * 0.01
        boundary_z = np.array(nc.variables["ZZON"][idx, :]) * 0.01

    eq_data["boundary_r"] = boundary_r
    eq_data["boundary_z"] = boundary_z
    eq_data["boundary_available"] = boundary_r is not None and boundary_z is not None

    # TRANSP: psimag, psilim from PSIRZ min/max when available (ensures consistency with flux grid)
    psirz_arr = eq_data.get("psirz")
    if psirz_arr is not None:
        eq_data["psimag"] = float(np.nanmin(psirz_arr))
        eq_data["psilim"] = float(np.nanmax(psirz_arr))

    # TRANSP: rcentr from LCFS geometric center if missing
    if eq_data.get("rcentr") is None and boundary_r is not None and boundary_z is not None:
        r_b = np.asarray(boundary_r)
        if r_b.size > 0:
            eq_data["rcentr"] = float(0.5 * (np.nanmax(r_b) + np.nanmin(r_b)))

    def _slice_profile(var) -> np.ndarray | None:
        dims = var.dimensions
        data = var[:]
        if "TIME" in dims or "TIME3" in dims:
            time_dim = "TIME" if "TIME" in dims else "TIME3"
            axis = dims.index(time_dim)
            data = np.take(data, idx, axis=axis)
        data = np.squeeze(data)
        if data.ndim != 1:
            return None
        return np.array(data)

    def _profile_axis_for_var(var, length: int) -> tuple[np.ndarray, str]:
        for dim in var.dimensions:
            if dim in nc.variables and len(nc.variables[dim]) == length:
                axis = np.array(nc.variables[dim][:])
                label = dim.lower()
                return axis, label
        for name in ("X", "XB", "PSIN", "PSI", "RHO", "RHON"):
            if name in nc.variables and len(nc.variables[name]) == length:
                axis = np.array(nc.variables[name][:])
                return axis, name.lower()
        return np.linspace(0.0, 1.0, length), "index"

    def _find_profile_var(candidates: list[str], tokens: list[str]) -> str | None:
        for name in candidates:
            if name in nc.variables:
                return name
        for key in nc.variables:
            key_lower = key.lower()
            if any(token in key_lower for token in tokens):
                var = nc.variables[key]
                if var.ndim >= 1 and var.shape[-1] > 4:
                    return key
        return None

    profiles: dict[str, Any] = {"axis_map": {}, "axis_label_map": {}}
    profile_candidates = {
        "q": (["Q", "QPROF", "QPROFILE", "QPSI"], ["qprofile", "q_prof", "qpsi", "q("]),
        "p": (["PPLAS", "P0NET", "PRES", "PRESS", "PBTH"], ["pplas", "p0net", "press", "pres"]),
        "j": (["PLCURTOT", "PLCURPLL", "PLCURPRP", "JTOR", "JPHI", "JPAR"], ["plcur", "jtor", "jphi", "jpar"]),
        "f": (["F", "FPOL", "FTOR", "GFUNC"], ["fpol", "ftor", "f(", "gfunc"]),
        "ffprime": (["FFPRIME", "FPRIME"], ["ffprime", "fprime"]),
        "pprime": (["PPRIME"], ["pprime"]),
        "ne": (["NE", "NE_FSA", "NEAVG", "NEBAR"], ["ne_fsa", "ne_avg", "nebar", "ne"]),
        "te": (["TE", "TE_FSA", "TEAVG", "TEBAR"], ["te_fsa", "te_avg", "tebar", "te"]),
    }

    for key, (candidates, tokens) in profile_candidates.items():
        var_name = _find_profile_var(candidates, tokens)
        if not var_name:
            continue
        var = nc.variables[var_name]
        data = _slice_profile(var)
        if data is None:
            continue
        axis, axis_label = _profile_axis_for_var(var, len(data))
        profiles.setdefault("axis", axis)
        profiles.setdefault("axis_label", axis_label)
        profiles["axis_map"][key] = axis
        profiles["axis_label_map"][key] = axis_label
        profiles[key] = data
        profiles[f"{key}_name"] = var_name

    eq_data["profiles"] = profiles

    # Calculate q_min from q profile
    if "q" in profiles:
        q_vals = profiles["q"]
        if len(q_vals) > 0 and np.any(~np.isnan(q_vals)):
            eq_data["q_min"] = float(np.nanmin(q_vals))

    # Calculate pressure peaking from pressure profile
    if "p" in profiles:
        p_vals = profiles["p"]
        axis_p = profiles.get("axis_map", {}).get("p", None)
        if axis_p is not None and len(axis_p) == len(p_vals) and len(p_vals) > 0:
            try:
                # Interpolate to get central pressure
                p0 = float(np.interp(0.0, axis_p, p_vals))
                # Calculate volume-averaged pressure (approximate as mean)
                p_avg = float(np.nanmean(p_vals))
                if p_avg > 0:
                    eq_data["pressure_peaking"] = p0 / p_avg
            except Exception:
                pass

    # Calculate non-inductive current fraction
    total_current = eq_data.get("ip")
    if total_current is not None and total_current != 0:
        # Look for non-inductive current components directly
        inbi_candidates = ["INBI", "IBEAM", "INBI_TOT", "INBI_CD"]
        irf_candidates = ["IRF", "IRF_TOT", "IRF_CD"]
        ibs_candidates = ["IBS", "IBOOT", "IBS_TOT"]
        
        inbi = None
        irf = None
        ibs = None
        
        for candidate in inbi_candidates:
            if candidate in nc.variables:
                var = nc.variables[candidate]
                try:
                    if len(var.shape) == 0:
                        inbi = float(var[:])
                    elif len(var.shape) == 1:
                        inbi = float(var[idx])
                    if inbi is not None:
                        break
                except Exception:
                    continue
        
        for candidate in irf_candidates:
            if candidate in nc.variables:
                var = nc.variables[candidate]
                try:
                    if len(var.shape) == 0:
                        irf = float(var[:])
                    elif len(var.shape) == 1:
                        irf = float(var[idx])
                    if irf is not None:
                        break
                except Exception:
                    continue
        
        for candidate in ibs_candidates:
            if candidate in nc.variables:
                var = nc.variables[candidate]
                try:
                    if len(var.shape) == 0:
                        ibs = float(var[:])
                    elif len(var.shape) == 1:
                        ibs = float(var[idx])
                    if ibs is not None:
                        break
                except Exception:
                    continue
        
        # Calculate non-inductive current
        i_noninductive = 0.0
        if inbi is not None:
            i_noninductive += abs(inbi)
            eq_data["inbi"] = inbi
        if irf is not None:
            i_noninductive += abs(irf)
            eq_data["irf"] = irf
        if ibs is not None:
            i_noninductive += abs(ibs)
            eq_data["ibs"] = ibs
        
        if i_noninductive > 0 and abs(total_current) > 0:
            eq_data["noninductive_fraction"] = i_noninductive / abs(total_current)

    # Map TRANSP profiles onto GEQDSK flux grid (nw points) for write_geqdsk_file
    rgrid = eq_data.get("rgrid")
    profiles = eq_data.get("profiles", {})
    if rgrid is not None and profiles:
        nw = int(np.size(rgrid))
        psi_norm = np.linspace(0.0, 1.0, nw)

        def _interp_profile(key: str, target_len: int) -> np.ndarray | None:
            data = profiles.get(key)
            axis = profiles.get("axis_map", {}).get(key)
            if data is None or axis is None or len(data) != len(axis):
                return None
            axis = np.asarray(axis)
            data = np.asarray(data)
            valid = np.isfinite(axis) & np.isfinite(data)
            if valid.sum() < 2:
                return None
            return np.interp(psi_norm, axis[valid], data[valid])

        if "q" in profiles:
            qpsi = _interp_profile("q", nw)
            if qpsi is not None:
                eq_data["qpsi"] = qpsi
        if "p" in profiles:
            pres = _interp_profile("p", nw)
            if pres is not None:
                eq_data["pres"] = pres
        if "ffprime" in profiles:
            ffprim = _interp_profile("ffprime", nw)
            if ffprim is not None:
                eq_data["ffprim"] = ffprim
        if "pprime" in profiles:
            pprime = _interp_profile("pprime", nw)
            if pprime is not None:
                eq_data["pprime"] = pprime
        if "f" in profiles:
            fpol = _interp_profile("f", nw)
            if fpol is not None:
                eq_data["fpol"] = fpol
        elif "GFUNC" in nc.variables:
            gfunc = np.array(nc.variables["GFUNC"][idx, :])
            n_g = len(gfunc)
            psi_g = np.linspace(0.0, 1.0, n_g)
            eq_data["fpol"] = np.interp(psi_norm, psi_g, gfunc)
        elif "FBX" in nc.variables and "RMAJM" in nc.variables:
            fbx = np.array(nc.variables["FBX"][idx, :])
            n_fbx = len(fbx)
            psi_fbx = np.linspace(0.0, 1.0, n_fbx)
            eq_data["fpol"] = np.interp(psi_norm, psi_fbx, fbx)

    nc.close()
    return eq_data


def extract_equilibrium_from_geqdsk(geqdsk_file: str | Path) -> dict[str, Any]:
    """
    Extract equilibrium data from a GEQDSK file.
    """
    path = Path(geqdsk_file)
    float_re = re.compile(r"[+-]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[Ee][+-]?\d+)?")

    def _take_floats(handle, count: int) -> list[float]:
        values: list[float] = []
        while len(values) < count:
            line = handle.readline()
            if not line:
                raise EOFError("Unexpected end of GEQDSK file while reading floats.")
            values.extend(float(x) for x in float_re.findall(line))
        if len(values) > count:
            values = values[:count]
        return values

    with path.open("r", encoding="ascii", errors="ignore") as handle:
        header_line = handle.readline()
        case_fields = [header_line[i : i + 8] for i in range(0, 48, 8)]
        rest = header_line[48:]
        idum = int(rest[0:4]) if len(rest) >= 4 and rest[0:4].strip() else 0
        nw = int(rest[4:8])
        nh = int(rest[8:12])

        rdim, zdim, rcentr, rleft, zmid = _take_floats(handle, 5)
        rmaxis, zmaxis, simag, sibry, bcentr = _take_floats(handle, 5)
        current, simag2, _, rmaxis2, _ = _take_floats(handle, 5)
        zmaxis2, _, sibry2, _, _ = _take_floats(handle, 5)

        if simag2 is not None:
            simag = simag2
        if sibry2 is not None:
            sibry = sibry2
        if rmaxis2 is not None:
            rmaxis = rmaxis2
        if zmaxis2 is not None:
            zmaxis = zmaxis2

        fpol = np.asarray(_take_floats(handle, nw), dtype=float)
        pres = np.asarray(_take_floats(handle, nw), dtype=float)
        ffprim = np.asarray(_take_floats(handle, nw), dtype=float)
        pprime = np.asarray(_take_floats(handle, nw), dtype=float)
        psirz = np.asarray(_take_floats(handle, nw * nh), dtype=float).reshape((nh, nw))
        qpsi = np.asarray(_take_floats(handle, nw), dtype=float)

        counts_line = handle.readline()
        if not counts_line:
            raise EOFError("Missing GEQDSK boundary counts line.")
        parts = counts_line.split()
        nbbbs = int(parts[0])
        limitr = int(parts[1])

        rbbbs_zbbbs = np.asarray(_take_floats(handle, 2 * nbbbs), dtype=float)
        rlim_zlim = np.asarray(_take_floats(handle, 2 * limitr), dtype=float)

    rbbbs = rbbbs_zbbbs[0::2]
    zbbbs = rbbbs_zbbbs[1::2]
    rlim = rlim_zlim[0::2]
    zlim = rlim_zlim[1::2]

    rgrid = np.linspace(rleft, rleft + rdim, nw)
    zgrid = np.linspace(zmid - 0.5 * zdim, zmid + 0.5 * zdim, nh)

    eq_data: dict[str, Any] = {
        "time": None,
        "time_index": None,
        "case_fields": case_fields,
        "idum": idum,
        "nr": nw,
        "nz": nh,
        "rgrid": rgrid,
        "zgrid": zgrid,
        "psirz": psirz,
        "fpol": fpol,
        "pres": pres,
        "ffprim": ffprim,
        "pprime": pprime,
        "qpsi": qpsi,
        "rmag": float(rmaxis),
        "zmag": float(zmaxis),
        "rcentr": float(rcentr),
        "bcentr": float(bcentr),
        "psimag": float(simag),
        "psilim": float(sibry),
        "ip": float(current),
        "boundary_r": rbbbs,
        "boundary_z": zbbbs,
        "boundary_available": nbbbs > 0,
        "wall_r": rlim,
        "wall_z": zlim,
        "units": "m",
        "source": "geqdsk",
    }

    return eq_data


def extract_equilibrium_from_file(
    equilibrium_file: str | Path,
    *,
    source: str = "auto",
    time_index: int = 0,
) -> dict[str, Any]:
    """
    Load equilibrium data from a CDF or GEQDSK file.
    """
    path = Path(equilibrium_file)
    if source == "auto":
        suffix = path.suffix.lower()
        if suffix in {".cdf", ".nc"}:
            source = "cdf"
        else:
            source = "geqdsk"

    if source == "cdf":
        return extract_equilibrium_from_cdf(str(path), time_index=time_index)
    if source == "geqdsk":
        return extract_equilibrium_from_geqdsk(path)

    raise ValueError(f"Unknown equilibrium source: {source}")


def plot_equilibrium_from_file(
    equilibrium_file: str | Path,
    *,
    backend: str = "auto",
    source: str = "auto",
    time_index: int = 0,
) -> Any:
    """
    Convenience wrapper to plot equilibrium data from a file.
    """
    eq_data = extract_equilibrium_from_file(
        equilibrium_file,
        source=source,
        time_index=time_index,
    )
    return plot_equilibrium(eq_data, backend=backend)


# Upsampling factor for contour extraction (finer grid → contour passes through X-points)
_CONTOUR_UPSAMPLE_FACTOR = 2


def _upsample_psirz(
    psirz: np.ndarray,
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    factor: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Upsample psi grid by factor using bilinear interpolation for finer contours."""
    if factor <= 1:
        return psirz, rgrid, zgrid
    nr, nz = len(rgrid), len(zgrid)
    nr_f = (nr - 1) * factor + 1
    nz_f = (nz - 1) * factor + 1
    r_fine = np.linspace(float(rgrid[0]), float(rgrid[-1]), nr_f)
    z_fine = np.linspace(float(zgrid[0]), float(zgrid[-1]), nz_f)
    # Vectorized: interpolate each row along r, then each column along z
    psirz_at_r = np.zeros((nz, nr_f), dtype=float)
    for j in range(nz):
        psirz_at_r[j, :] = np.interp(r_fine, rgrid, psirz[j, :])
    psirz_fine = np.zeros((nz_f, nr_f), dtype=float)
    for i in range(nr_f):
        psirz_fine[:, i] = np.interp(z_fine, zgrid, psirz_at_r[:, i])
    return psirz_fine, r_fine, z_fine


def _contour_path_at_level(
    rgrid: np.ndarray,
    zgrid: np.ndarray,
    psirz: np.ndarray,
    level: float,
    upsample_factor: int = 1,
) -> list[np.ndarray]:
    if upsample_factor > 1:
        psirz, rgrid, zgrid = _upsample_psirz(psirz, rgrid, zgrid, upsample_factor)
    fig, ax = plt.subplots()
    try:
        rr, zz = np.meshgrid(rgrid, zgrid)
        contours = ax.contour(rr, zz, psirz, levels=[level])
        segments = contours.allsegs[0] if contours.allsegs else []
        paths = [segment for segment in segments if segment.size > 0]
        return paths
    finally:
        plt.close(fig)


def _smooth_contour_segment(seg: np.ndarray, n_points: int = 200) -> np.ndarray:
    """Smooth a contour segment with a parametric cubic spline."""
    if seg.shape[0] < 4:
        return seg
    try:
        from scipy.interpolate import CubicSpline
    except ImportError:
        return seg
    n = seg.shape[0]
    t = np.arange(n, dtype=float)
    extent = np.ptp(seg[:, 0]) + np.ptp(seg[:, 1]) + 1e-12
    is_closed = np.hypot(seg[0, 0] - seg[-1, 0], seg[0, 1] - seg[-1, 1]) < 1e-10 * extent
    t_smooth = np.linspace(0, n - 1, n_points)
    if is_closed:
        cs_r = CubicSpline(t, seg[:, 0], bc_type="periodic")
        cs_z = CubicSpline(t, seg[:, 1], bc_type="periodic")
    else:
        cs_r = CubicSpline(t, seg[:, 0])
        cs_z = CubicSpline(t, seg[:, 1])
    return np.column_stack([cs_r(t_smooth), cs_z(t_smooth)])


def _plot_contours_on_axes(
    ax: plt.Axes,
    rr: np.ndarray,
    zz: np.ndarray,
    psirz: np.ndarray,
    levels: np.ndarray | list[float],
    *,
    use_spline: bool = True,
    **kwargs: Any,
) -> None:
    """Plot contours on axes, optionally smoothed with cubic spline."""
    fig_tmp, ax_tmp = plt.subplots()
    try:
        cs = ax_tmp.contour(rr, zz, psirz, levels=levels)
        allsegs = cs.allsegs
    finally:
        plt.close(fig_tmp)
    n_levels = len(allsegs)
    for lev_idx in range(n_levels):
        for seg in allsegs[lev_idx]:
            if seg.size == 0:
                continue
            path = _smooth_contour_segment(seg) if use_spline else seg
            ax.plot(path[:, 0], path[:, 1], **kwargs)


def _resample_curve(curve: np.ndarray, count: int = 200) -> np.ndarray:
    if curve.size == 0:
        return curve
    diffs = np.diff(curve, axis=0)
    seg_lengths = np.sqrt((diffs**2).sum(axis=1))
    total = float(seg_lengths.sum())
    if total == 0:
        return np.repeat(curve[:1], count, axis=0)
    s = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    target = np.linspace(0.0, total, count)
    resampled = []
    idx = 0
    for t in target:
        while idx < len(seg_lengths) - 1 and s[idx + 1] < t:
            idx += 1
        seg_start = curve[idx]
        seg_end = curve[idx + 1]
        seg_len = seg_lengths[idx] if seg_lengths[idx] > 0 else 1.0
        frac = (t - s[idx]) / seg_len
        resampled.append(seg_start + frac * (seg_end - seg_start))
    return np.array(resampled)


def _mean_symmetric_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("inf")
    def mean_nn(x, y):
        dists = []
        for pt in x:
            diff = y - pt
            dists.append(float(np.min(np.sum(diff**2, axis=1)) ** 0.5))
        return float(np.mean(dists))
    return 0.5 * (mean_nn(a, b) + mean_nn(b, a))


def _contour_perimeter(path: np.ndarray) -> float:
    """Perimeter of a closed contour (path[:, 0]=r, path[:, 1]=z)."""
    if path is None or path.shape[0] < 2:
        return float("inf")
    dr = np.diff(path[:, 0])
    dz = np.diff(path[:, 1])
    return float(np.sum(np.sqrt(dr**2 + dz**2)))


def print_xpoint_lcfs_diagnostic(
    eq_data: dict[str, Any],
    post_legacy: dict[str, Any],
    post_new: dict[str, Any],
) -> None:
    """Print X-point and LCFS difference metrics between legacy and new methods."""
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    if rgrid is None or zgrid is None:
        return
    dr = float(np.median(np.diff(rgrid)))
    dz = float(np.median(np.diff(zgrid)))
    grid_spacing = max(dr, dz)

    print("\n" + "=" * 60)
    print("DIAGNOSTIC: method differences (legacy vs subgrid_quadratic + levelset_projected)")
    print("=" * 60)
    print(f"Grid spacing: dR={dr:.6f} m, dZ={dz:.6f} m (ref={grid_spacing:.6f} m)")

    xp_leg = post_legacy.get("xpoints", [])
    xp_new = post_new.get("xpoints", [])
    if xp_leg and xp_new:
        for i, leg in enumerate(xp_leg):
            rl, zl = leg["r"], leg["z"]
            best_dist = float("inf")
            best_new = None
            for new in xp_new:
                d = np.sqrt((new["r"] - rl) ** 2 + (new["z"] - zl) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_new = new
            if best_new is not None:
                rn, zn = best_new["r"], best_new["z"]
                print(f"\nX-point [{i}] legacy vs subgrid:")
                print(f"  Legacy:  R={rl:.6f} m  Z={zl:.6f} m")
                print(f"  Subgrid: R={rn:.6f} m  Z={zn:.6f} m")
                print(f"  ΔR={rn - rl:+.6f} m  ΔZ={zn - zl:+.6f} m")
                print(f"  Distance: {best_dist:.6f} m  ({best_dist / grid_spacing:.2f} grid spacings)")
    else:
        print("\nX-point: legacy=%d, subgrid=%d (cannot compare)" % (len(xp_leg), len(xp_new)))

    lr_leg = post_legacy.get("lcfs_r")
    lz_leg = post_legacy.get("lcfs_z")
    lr_new = post_new.get("lcfs_r")
    lz_new = post_new.get("lcfs_z")
    if lr_leg is not None and lz_leg is not None and lr_new is not None and lz_new is not None:
        path_leg = np.column_stack((np.asarray(lr_leg), np.asarray(lz_leg)))
        path_new = np.column_stack((np.asarray(lr_new), np.asarray(lz_new)))
        if path_leg.shape[0] >= 5 and path_new.shape[0] >= 5:
            n_pts = 200
            a = _resample_curve(path_leg, n_pts)
            b = _resample_curve(path_new, n_pts)
            msd = _mean_symmetric_distance(a, b)
            perim_leg = np.sum(np.sqrt(np.sum(np.diff(path_leg, axis=0) ** 2, axis=1)))
            perim_new = np.sum(np.sqrt(np.sum(np.diff(path_new, axis=0) ** 2, axis=1)))
            print(f"\nLCFS:")
            print(f"  Mean symmetric distance: {msd:.6f} m  ({msd / grid_spacing:.2f} grid spacings)")
            print(f"  Perimeter legacy: {perim_leg:.4f} m  new: {perim_new:.4f} m  Δ={perim_new - perim_leg:+.4f} m")
        else:
            print("\nLCFS: too few points to compare")
    else:
        leg_ok = lr_leg is not None and lz_leg is not None
        new_ok = lr_new is not None and lz_new is not None
        print("\nLCFS: one or both missing (legacy=%s, new=%s)" % (leg_ok, new_ok))
    print()


def _extract_lcfs_from_separatrix_contours(
    separatrix_contours: list[dict[str, Any]],
    axis_r: float | None,
    axis_z: float | None,
    xpoints: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """
    From separatrix contours (red lines at psi_sep), extract the closed contour
    that contains the axis and passes through X-points. For diverted equilibria
    the LCFS is the separatrix, so we pick the contour closest to X-points.
    """
    if not separatrix_contours or axis_r is None or axis_z is None:
        return {"r": None, "z": None, "eps": None, "source": "none"}

    closed_containing_axis: list[np.ndarray] = []
    for c in separatrix_contours:
        r = c.get("r")
        z = c.get("z")
        if r is None or z is None:
            continue
        r = np.asarray(r)
        z = np.asarray(z)
        if r.size < 5 or z.size < 5:
            continue
        path = np.column_stack((r, z))
        if not np.allclose(path[0], path[-1], atol=1e-3):
            continue
        poly = MplPath(path)
        if not poly.contains_point((axis_r, axis_z)):
            continue
        closed_containing_axis.append(path)

    if not closed_containing_axis:
        return {"r": None, "z": None, "eps": None, "source": "none"}

    # For diverted equilibria, pick the contour that passes through X-points
    # (closest to them); otherwise use smallest perimeter
    if xpoints:
        points = [(xpt["r"], xpt["z"]) for xpt in xpoints if xpt.get("r") is not None and xpt.get("z") is not None]
        if points:
            chosen = _closest_path_to_points(closed_containing_axis, points)
            if chosen is not None:
                return {"r": chosen[:, 0], "z": chosen[:, 1], "eps": None, "source": "separatrix_contours"}

    # Fallback: smallest perimeter
    candidates = [(_contour_perimeter(p), p[:, 0], p[:, 1]) for p in closed_containing_axis]
    candidates.sort(key=lambda x: x[0])
    _, lcfs_r, lcfs_z = candidates[0]
    return {"r": lcfs_r, "z": lcfs_z, "eps": None, "source": "separatrix_contours"}


def _select_closed_contour(
    paths: list[np.ndarray],
    axis_r: float | None,
    axis_z: float | None,
) -> np.ndarray | None:
    if not paths or axis_r is None or axis_z is None:
        return None
    for path in sorted(paths, key=lambda p: p.shape[0], reverse=True):
        if path.shape[0] < 5:
            continue
        if not np.allclose(path[0], path[-1], atol=1e-3):
            continue
        poly = MplPath(path)
        if poly.contains_point((axis_r, axis_z)):
            return path
    return None


def _extract_lcfs_stable(
    eq_data: dict[str, Any],
    psi_x: float | None,
    *,
    axis_r: float | None = None,
    axis_z: float | None = None,
) -> dict[str, Any]:
    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    if axis_r is None:
        axis_r = eq_data.get("rmag")
    if axis_z is None:
        axis_z = eq_data.get("zmag")
    if psirz is None or rgrid is None or zgrid is None or psi_x is None:
        return {"r": None, "z": None, "eps": None}

    h = min(float(np.min(np.diff(rgrid))), float(np.min(np.diff(zgrid))))
    psi_min = float(np.nanmin(psirz))
    psi_max = float(np.nanmax(psirz))
    psi_range = psi_max - psi_min
    psi_axis = _bilinear_interpolate(psirz, rgrid, zgrid, float(axis_r), float(axis_z))
    psi_gap = abs(psi_x - psi_axis) if psi_axis is not None else None
    eps_min = 0.005 * psi_range
    eps_max = 0.08 * psi_range
    if psi_gap is not None and psi_gap > 0:
        eps_min = max(eps_min, 0.02 * psi_gap)
        eps_max = max(eps_max, 0.6 * psi_gap)
    if eps_max <= eps_min:
        eps_min = 0.005 * psi_range
        eps_max = 0.2 * psi_range
    eps_values = np.linspace(eps_min, eps_max, 24)
    last_curve = None
    stable_count = 0
    tau = 3.0 * h
    for eps in eps_values:
        if psi_axis is None or psi_x >= psi_axis:
            level = psi_x - eps
        else:
            level = psi_x + eps
        if level <= psi_min or level >= psi_max:
            continue
        paths = _contour_path_at_level(rgrid, zgrid, psirz, level)
        curve = _select_closed_contour(paths, axis_r, axis_z)
        if curve is None:
            stable_count = 0
            last_curve = None
            continue
        if last_curve is None:
            last_curve = curve
            stable_count = 1
            continue
        a = _resample_curve(last_curve, 200)
        b = _resample_curve(curve, 200)
        dist = _mean_symmetric_distance(a, b)
        if dist <= tau:
            stable_count += 1
        else:
            stable_count = 0
        last_curve = curve
        if stable_count >= 3:
            return {"r": curve[:, 0], "z": curve[:, 1], "eps": float(eps)}
    if last_curve is not None:
        return {"r": last_curve[:, 0], "z": last_curve[:, 1], "eps": None}
    return {"r": None, "z": None, "eps": None}


def _midplane_radius(curve_r: np.ndarray, curve_z: np.ndarray, z0: float) -> float | None:
    if curve_r is None or curve_z is None:
        return None
    if curve_r.size == 0:
        return None
    z_tol = max(1e-6, 0.01 * (curve_z.max() - curve_z.min()))
    mask = np.abs(curve_z - z0) <= z_tol
    if not np.any(mask):
        idx = int(np.argmin(np.abs(curve_z - z0)))
        return float(curve_r[idx])
    return float(np.max(curve_r[mask]))


def _midplane_intersections(
    curve_r: np.ndarray | None,
    curve_z: np.ndarray | None,
    z0: float,
) -> list[float]:
    if curve_r is None or curve_z is None:
        return []
    if curve_r.size == 0 or curve_z.size == 0:
        return []
    intersections: list[float] = []
    for r1, z1, r2, z2 in zip(curve_r[:-1], curve_z[:-1], curve_r[1:], curve_z[1:]):
        if (z1 - z0) == 0 and (z2 - z0) == 0:
            intersections.extend([float(r1), float(r2)])
            continue
        if (z1 - z0) * (z2 - z0) <= 0 and z1 != z2:
            t = (z0 - z1) / (z2 - z1)
            if 0.0 <= t <= 1.0:
                intersections.append(float(r1 + t * (r2 - r1)))
    if not intersections:
        return []
    intersections = sorted(intersections)
    deduped = [intersections[0]]
    for val in intersections[1:]:
        if abs(val - deduped[-1]) > 1e-4:
            deduped.append(val)
    return deduped


def _segment_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
    tol: float = 1e-9,
) -> tuple[float, float] | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < tol:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        xi = x1 + t * (x2 - x1)
        yi = y1 + t * (y2 - y1)
        return (float(xi), float(yi))
    return None


def _curve_intersections(
    r1: np.ndarray | None,
    z1: np.ndarray | None,
    r2: np.ndarray | None,
    z2: np.ndarray | None,
) -> list[tuple[float, float]]:
    if r1 is None or z1 is None or r2 is None or z2 is None:
        return []
    if r1.size < 2 or r2.size < 2:
        return []
    intersections: list[tuple[float, float]] = []
    for i in range(len(r1) - 1):
        p1 = (float(r1[i]), float(z1[i]))
        p2 = (float(r1[i + 1]), float(z1[i + 1]))
        for j in range(len(r2) - 1):
            q1 = (float(r2[j]), float(z2[j]))
            q2 = (float(r2[j + 1]), float(z2[j + 1]))
            hit = _segment_intersection(p1, p2, q1, q2)
            if hit is not None:
                intersections.append(hit)
    return intersections


def _format_time_ms(eq_data: dict[str, Any]) -> str | None:
    time_val = eq_data.get("time")
    if time_val is None:
        return None
    return f"{time_val * 1e3:7.1f} ms"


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


def _estimate_psilim(eq_data: dict[str, Any]) -> float | None:
    if eq_data.get("psilim") is not None:
        return eq_data["psilim"]

    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    if psirz is None or rgrid is None or zgrid is None:
        return None

    boundary_r = eq_data.get("boundary_r")
    boundary_z = eq_data.get("boundary_z")
    if boundary_r is not None and boundary_z is not None:
        psi_vals = []
        for r_val, z_val in zip(boundary_r, boundary_z):
            psi = _bilinear_interpolate(psirz, rgrid, zgrid, float(r_val), float(z_val))
            if psi is not None:
                psi_vals.append(psi)
        if psi_vals:
            return float(np.median(psi_vals))

    psimag = eq_data.get("psimag")
    psimin = float(np.nanmin(psirz))
    psimax = float(np.nanmax(psirz))
    if psimag is None:
        return psimax
    if abs(psimag - psimin) < abs(psimag - psimax):
        return psimax
    return psimin


def _find_critical_points(eq_data: dict[str, Any]) -> dict[str, Any]:
    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    if psirz is None or rgrid is None or zgrid is None:
        return {"axis": None, "xpoints": []}

    dpsi_dz, dpsi_dr = np.gradient(psirz, zgrid, rgrid)
    grad_mag = np.sqrt(dpsi_dr**2 + dpsi_dz**2)
    d2psi_drr = np.gradient(dpsi_dr, rgrid, axis=1)
    d2psi_dzz = np.gradient(dpsi_dz, zgrid, axis=0)
    d2psi_drz = np.gradient(dpsi_dr, zgrid, axis=0)
    det = d2psi_drr * d2psi_dzz - d2psi_drz**2
    trace = d2psi_drr + d2psi_dzz

    inner_mask = np.ones_like(grad_mag, dtype=bool)
    inner_mask[[0, -1], :] = False
    inner_mask[:, [0, -1]] = False
    grad_vals = grad_mag[inner_mask]
    if grad_vals.size == 0:
        return {"axis": None, "xpoints": []}

    grad_thresh = np.percentile(grad_vals, 1.0)
    local_min = inner_mask.copy()
    for dz in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if dz == 0 and dr == 0:
                continue
            local_min &= grad_mag <= np.roll(grad_mag, shift=(dz, dr), axis=(0, 1))
    local_min &= inner_mask
    candidates = np.argwhere(local_min & (grad_mag <= grad_thresh))

    axis_candidates = []
    minima_candidates = []
    maxima_candidates = []
    xpoint_candidates = []
    for zi, ri in candidates:
        point = {
            "r": float(rgrid[ri]),
            "z": float(zgrid[zi]),
            "psi": float(psirz[zi, ri]),
            "grad": float(grad_mag[zi, ri]),
            "det": float(det[zi, ri]),
            "trace": float(trace[zi, ri]),
        }
        if det[zi, ri] > 0:
            axis_candidates.append(point)
            if trace[zi, ri] > 0:
                minima_candidates.append(point)
            elif trace[zi, ri] < 0:
                maxima_candidates.append(point)
        elif det[zi, ri] < 0:
            xpoint_candidates.append(point)

    axis = None
    if axis_candidates:
        rmag = eq_data.get("rmag")
        zmag = eq_data.get("zmag")
        if rmag is not None and zmag is not None:
            axis = min(
                axis_candidates,
                key=lambda c: (c["r"] - rmag) ** 2 + (c["z"] - zmag) ** 2,
            )
        else:
            psimag = eq_data.get("psimag")
            psimin = float(np.nanmin(psirz))
            psimax = float(np.nanmax(psirz))
            want_min = True
            if psimag is not None:
                want_min = abs(psimag - psimin) <= abs(psimag - psimax)
            if want_min and minima_candidates:
                axis = min(minima_candidates, key=lambda c: c["psi"])
            elif (not want_min) and maxima_candidates:
                axis = max(maxima_candidates, key=lambda c: c["psi"])
            else:
                axis = min(axis_candidates, key=lambda c: c["grad"])
    else:
        psimag = eq_data.get("psimag")
        psimin = float(np.nanmin(psirz))
        psimax = float(np.nanmax(psirz))
        use_min = True
        if psimag is not None:
            use_min = abs(psimag - psimin) <= abs(psimag - psimax)
        if use_min:
            zi, ri = np.unravel_index(int(np.nanargmin(psirz)), psirz.shape)
        else:
            zi, ri = np.unravel_index(int(np.nanargmax(psirz)), psirz.shape)
        axis = {
            "r": float(rgrid[ri]),
            "z": float(zgrid[zi]),
            "psi": float(psirz[zi, ri]),
            "grad": float(grad_mag[zi, ri]),
            "det": float(det[zi, ri]),
            "trace": float(trace[zi, ri]),
        }

    return {"axis": axis, "xpoints": xpoint_candidates}


def _insert_xpoint_as_vertex(contour: np.ndarray, xpt: dict[str, float]) -> np.ndarray:
    """Insert X-point (r, z) as a vertex in the contour at the closest segment."""
    if contour.shape[0] < 2:
        return contour
    rx, zx = float(xpt["r"]), float(xpt["z"])
    best_i = 0
    best_dist = float("inf")
    n = contour.shape[0]
    for i in range(n - 1):
        a, b = contour[i], contour[i + 1]
        ar, az = a[0], a[1]
        br, bz = b[0], b[1]
        # Closest point on segment to (rx, zx)
        t = ((rx - ar) * (br - ar) + (zx - az) * (bz - az)) / (
            (br - ar) ** 2 + (bz - az) ** 2 + 1e-20
        )
        t = float(np.clip(t, 0.0, 1.0))
        cr, cz = ar + t * (br - ar), az + t * (bz - az)
        d = np.sqrt((rx - cr) ** 2 + (zx - cz) ** 2)
        if d < best_dist:
            best_dist = d
            best_i = i
    # Insert (rx, zx) between vertices best_i and best_i+1
    new_pt = np.array([[rx, zx]], dtype=contour.dtype)
    return np.concatenate([contour[: best_i + 1], new_pt, contour[best_i + 1 :]], axis=0)


def _replace_contour_segment_with_quadratic(
    contour: np.ndarray,
    xpt: dict[str, Any],
    patch_half_r: float = 0.15,
    patch_half_z: float = 0.18,
) -> np.ndarray:
    """
    Replace the contour segment in the patch around the X-point with the quadratic
    level set from the subgrid reconstruction. Produces a perfect cross through the X-point.
    Falls back to _insert_xpoint_as_vertex if quadratic coeffs are not available.
    """
    from transpai.xpoint_lcfs import sample_quadratic_level_set

    if contour.shape[0] < 3:
        return contour
    rx, zx = float(xpt["r"]), float(xpt["z"])
    r_min, r_max = rx - patch_half_r, rx + patch_half_r
    z_min, z_max = zx - patch_half_z, zx + patch_half_z

    # Find vertices inside the patch
    in_patch = (
        (contour[:, 0] >= r_min) & (contour[:, 0] <= r_max)
        & (contour[:, 1] >= z_min) & (contour[:, 1] <= z_max)
    )
    indices = np.where(in_patch)[0]
    if len(indices) < 2:
        return _insert_xpoint_as_vertex(contour, xpt)

    i_first, i_last = int(indices[0]), int(indices[-1])
    p_start = tuple(contour[i_first])
    p_end = tuple(contour[i_last])

    quad_sample = sample_quadratic_level_set(
        xpt, r_min, r_max, z_min, z_max,
        p_start=p_start, p_end=p_end,
        n_per_branch=48,
    )
    if quad_sample is None or quad_sample.shape[0] < 3:
        return _insert_xpoint_as_vertex(contour, xpt)

    return np.concatenate([contour[:i_first], quad_sample, contour[i_last + 1 :]], axis=0)


def _closest_path_to_points(paths: list[np.ndarray], points: list[tuple[float, float]]) -> np.ndarray | None:
    if not paths or not points:
        return None
    best_path = None
    best_score = None
    for path in paths:
        if path.size == 0:
            continue
        score = 0.0
        for pr, pz in points:
            dr = path[:, 0] - pr
            dz = path[:, 1] - pz
            dist2 = dr**2 + dz**2
            score += float(np.min(dist2))
        if best_score is None or score < best_score:
            best_score = score
            best_path = path
    return best_path


def _extract_separatrix(eq_data: dict[str, Any], psi_sep: float | None, xpoints: list[dict[str, float]]) -> dict[str, Any]:
    boundary_r = eq_data.get("boundary_r")
    boundary_z = eq_data.get("boundary_z")
    if boundary_r is not None and boundary_z is not None:
        return {"r": boundary_r, "z": boundary_z, "source": "boundary"}

    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    if psirz is None or rgrid is None or zgrid is None or psi_sep is None:
        return {"r": None, "z": None, "source": "none"}

    contours = _contour_path_at_level(
        rgrid, zgrid, psirz, psi_sep, upsample_factor=_CONTOUR_UPSAMPLE_FACTOR
    )
    if not contours:
        return {"r": None, "z": None, "source": "none"}
    points = [(xpt["r"], xpt["z"]) for xpt in xpoints] if xpoints else []
    chosen = _closest_path_to_points(contours, points)
    if chosen is None:
        chosen = max(contours, key=lambda p: p.shape[0])
    return {"r": chosen[:, 0], "z": chosen[:, 1], "source": "psi_x"}


def _extract_separatrix_contours(
    eq_data: dict[str, Any],
    xpoints: list[dict[str, float]],
    psi_sep: float | None = None,
    include_xpoint_vertices: bool = False,
) -> list[dict[str, Any]]:
    """Extract contours at psi_x (per X-point) that pass through each X-point.
    Uses each X-point's psi so red matches the contours in the X-point zooms.
    Yellow (LCFS) is the single closed contour from these that contains the axis.
    When include_xpoint_vertices is True, insert X-points as vertices so contours cross there.
    """
    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    if psirz is None or rgrid is None or zgrid is None:
        return []
    contours_list: list[dict[str, Any]] = []
    if len(rgrid) > 1 and len(zgrid) > 1:
        dr = float(np.median(np.diff(rgrid)))
        dz = float(np.median(np.diff(zgrid)))
        tol = 2.0 * max(abs(dr), abs(dz))
    else:
        tol = 0.02
    seen_keys: set[tuple[float, float]] = set()
    for xpt in xpoints:
        # Use psi_x per X-point so red matches the zoom inset contours (which use psi_x)
        level = xpt.get("psi") if xpt.get("psi") is not None else psi_sep
        if level is None:
            continue
        contours = _contour_path_at_level(
            rgrid, zgrid, psirz, float(level),
            upsample_factor=_CONTOUR_UPSAMPLE_FACTOR,
        )
        if not contours:
            continue
        matches: list[np.ndarray] = []
        for contour in contours:
            if contour.size == 0:
                continue
            dx = contour[:, 0] - xpt["r"]
            dz = contour[:, 1] - xpt["z"]
            if float(np.min(np.hypot(dx, dz))) <= tol:
                matches.append(contour)
        if not matches:
            chosen = _closest_path_to_points(contours, [(xpt["r"], xpt["z"])])
            if chosen is None:
                chosen = max(contours, key=lambda p: p.shape[0])
            matches = [chosen]
        for contour in matches:
            key = (round(float(contour[0, 0]), 6), round(float(contour[0, 1]), 6))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            path = np.array(contour, dtype=float)
            contours_list.append(
                {
                    "r": path[:, 0],
                    "z": path[:, 1],
                    "psi": float(level),
                    "xpoint": xpt,
                }
            )
    return contours_list


def _detect_xpoints(eq_data: dict[str, Any]) -> list[dict[str, float]]:
    return _find_critical_points(eq_data)["xpoints"]


def postprocess_equilibrium(
    eq_data: dict[str, Any],
    *,
    xpoint_method: str = "legacy",
    lcfs_method: str = "legacy",
    include_xpoint_vertices: bool = False,
    lcfs_patch_enabled: bool = False,
    lcfs_patch_method: str = "parametric_spline",
    lcfs_patch_r_in_cells: float = 2.5,
    lcfs_patch_r_out_cells: float = 7.0,
    lcfs_patch_blend_width_cells: float = 1.5,
    lcfs_patch_poly_order: int = 4,
    xpoint_display: str = "raw",
) -> dict[str, Any]:
    """Compute LCFS metrics, Miller parameters, dRsep, and diverted flag.

    Args:
        eq_data: Equilibrium data with psirz, rgrid, zgrid, etc.
        xpoint_method: "legacy" | "subgrid_quadratic"
        lcfs_method: "legacy" | "levelset_projected" | "trace_from_xpoint"
    """
    result: dict[str, Any] = {}
    psilim = _estimate_psilim(eq_data)
    if eq_data.get("psilim") is None:
        eq_data["psilim"] = psilim
    crit = _find_critical_points(eq_data)
    axis = crit["axis"]
    axis_r = axis["r"] if axis else None
    axis_z = axis["z"] if axis else None

    psi_sep = None
    if xpoint_method == "subgrid_quadratic":
        from transpai.xpoint_lcfs import find_xpoints_subgrid_quadratic, estimate_psi_sep_from_xpoints
        psirz = eq_data.get("psirz")
        rgrid = eq_data.get("rgrid")
        zgrid = eq_data.get("zgrid")
        if psirz is not None and rgrid is not None and zgrid is not None and axis_r is not None and axis_z is not None:
            xpoints_raw = find_xpoints_subgrid_quadratic(psirz, rgrid, zgrid, axis_r, axis_z)
            xpoints = [dict(x) for x in xpoints_raw]
            if not xpoints:
                xpoints = crit["xpoints"]
            else:
                psi_sep, xpoints = estimate_psi_sep_from_xpoints(psirz, rgrid, zgrid, xpoints)
        else:
            xpoints = crit["xpoints"]
    else:
        xpoints = crit["xpoints"]

    if psi_sep is None and xpoints:
        psi_sep = float(np.mean([xp["psi"] for xp in xpoints if "psi" in xp]))
    if psi_sep is None:
        psi_sep = psilim
    separatrix = _extract_separatrix(eq_data, psi_sep, xpoints)
    separatrix_contours = _extract_separatrix_contours(
        eq_data, xpoints, psi_sep=psi_sep, include_xpoint_vertices=include_xpoint_vertices
    )

    # Yellow (LCFS) = single closed contour from red (separatrix_contours) that contains the axis and passes through X-points
    lcfs: dict[str, Any] = {"r": None, "z": None, "eps": None, "source": "none"}
    if lcfs_method == "trace_from_xpoint" and xpoints and axis_r is not None and axis_z is not None:
        from transpai.xpoint_lcfs import trace_lcfs_from_xpoint, extract_lcfs_levelset_projected
        psirz = eq_data.get("psirz")
        rgrid = eq_data.get("rgrid")
        zgrid = eq_data.get("zgrid")
        if psirz is not None and rgrid is not None and zgrid is not None:
            xpt = xpoints[0]
            lcfs_result = trace_lcfs_from_xpoint(psirz, rgrid, zgrid, xpt, axis_r, axis_z)
            if lcfs_result is not None:
                lcfs = {"r": lcfs_result[0], "z": lcfs_result[1], "eps": None, "source": "trace_from_xpoint"}
            else:
                lcfs_result = extract_lcfs_levelset_projected(
                    psirz, rgrid, zgrid, psi_sep, xpoints, axis_r, axis_z
                )
                if lcfs_result is not None:
                    lcfs = {"r": lcfs_result[0], "z": lcfs_result[1], "eps": None, "source": "levelset_projected"}
    if lcfs["r"] is None:
        lcfs = _extract_lcfs_from_separatrix_contours(
            separatrix_contours, axis_r, axis_z, xpoints=xpoints
        )
    if lcfs["r"] is None and lcfs_method == "levelset_projected" and xpoints and axis_r is not None and axis_z is not None:
        from transpai.xpoint_lcfs import extract_lcfs_levelset_projected
        psirz = eq_data.get("psirz")
        rgrid = eq_data.get("rgrid")
        zgrid = eq_data.get("zgrid")
        if psirz is not None and rgrid is not None and zgrid is not None:
            lcfs_result = extract_lcfs_levelset_projected(
                psirz, rgrid, zgrid, psi_sep, xpoints, axis_r, axis_z
            )
            if lcfs_result is not None:
                lcfs = {"r": lcfs_result[0], "z": lcfs_result[1], "eps": None, "source": "levelset_projected"}
    # Fallback for diverted: use separatrix directly (same contour as red line)
    if lcfs["r"] is None and xpoints and separatrix.get("source") == "psi_x":
        sr, sz = separatrix.get("r"), separatrix.get("z")
        if sr is not None and sz is not None and len(sr) > 2:
            lcfs = {"r": np.asarray(sr), "z": np.asarray(sz), "eps": None, "source": "separatrix"}
    if lcfs["r"] is None:
        lcfs = _extract_lcfs_stable(
            eq_data,
            psi_sep,
            axis_r=axis_r,
            axis_z=axis_z,
        )
    if lcfs["r"] is None:
        boundary_r = eq_data.get("boundary_r")
        boundary_z = eq_data.get("boundary_z")
        if boundary_r is not None and boundary_z is not None and len(boundary_r) > 2:
            lcfs = {"r": np.asarray(boundary_r), "z": np.asarray(boundary_z), "eps": None, "source": "boundary"}
    result["lcfs_source"] = lcfs.get("source", "stable") if lcfs["r"] is not None else None
    result["lcfs_r"] = lcfs["r"]
    result["lcfs_z"] = lcfs["z"]
    result["lcfs_r_raw"] = lcfs["r"]
    result["lcfs_z_raw"] = lcfs["z"]
    result["lcfs_eps"] = lcfs["eps"]
    result["separatrix_r"] = separatrix["r"]
    result["separatrix_z"] = separatrix["z"]
    result["separatrix_source"] = separatrix.get("source", "none")
    result["separatrix_contours"] = separatrix_contours
    result["xpoints"] = xpoints
    result["is_diverted"] = len(xpoints) > 0
    result["psilim"] = psilim
    result["psi_sep"] = psi_sep
    if axis:
        result["axis_r"] = axis["r"]
        result["axis_z"] = axis["z"]
        result["psiaxis"] = axis["psi"]

    lcfs_r = result["lcfs_r"]
    lcfs_z = result["lcfs_z"]
    wall_r = eq_data.get("wall_r")
    wall_z = eq_data.get("wall_z")
    if wall_r is not None and wall_z is not None:
        result["wall_r"] = wall_r
        result["wall_z"] = wall_z
    if lcfs_r is not None and lcfs_z is not None:
        rmax = float(np.max(lcfs_r))
        rmin = float(np.min(lcfs_r))
        zmax = float(np.max(lcfs_z))
        zmin = float(np.min(lcfs_z))
        r0 = 0.5 * (rmax + rmin)
        a = 0.5 * (rmax - rmin)
        if a <= 0:
            a = None
            kappa = None
        else:
            kappa = (zmax - zmin) / (2.0 * a)

        r_at_zmax = float(lcfs_r[np.argmax(lcfs_z)])
        r_at_zmin = float(lcfs_r[np.argmin(lcfs_z)])
        delta_upper = (r0 - r_at_zmax) / a if a else None
        delta_lower = (r0 - r_at_zmin) / a if a else None
        delta_avg = None
        if delta_upper is not None and delta_lower is not None:
            delta_avg = 0.5 * (delta_upper + delta_lower)

        result.update(
            {
                "Rmax": rmax,
                "Rmin": rmin,
                "Zmax": zmax,
                "Zmin": zmin,
                "R0": r0,
                "a": a,
                "kappa": kappa,
                "delta_upper": delta_upper,
                "delta_lower": delta_lower,
                "delta_avg": delta_avg,
            }
        )

        rgrid = eq_data.get("rgrid")
        zgrid = eq_data.get("zgrid")
        if rgrid is not None:
            result["outer_gap"] = float(np.max(rgrid)) - rmax
            result["inner_gap"] = rmin - float(np.min(rgrid))
        if zgrid is not None:
            result["top_gap"] = float(np.max(zgrid)) - zmax
            result["bottom_gap"] = zmin - float(np.min(zgrid))

        axis_r = result.get("axis_r", eq_data.get("rmag"))
        zmid = result.get("axis_z", eq_data.get("zmag", 0.0))
        lcfs_mid = _midplane_intersections(lcfs_r, lcfs_z, zmid)
        if lcfs_mid and axis_r is not None:
            r_lcfs_out = max(lcfs_mid)
            out_candidates: list[float] = []
            for contour in separatrix_contours:
                sep_mid = _midplane_intersections(contour.get("r"), contour.get("z"), zmid)
                for r_sep in sep_mid:
                    if r_sep >= axis_r:
                        out_candidates.append(r_sep)
            if out_candidates:
                r_out = min(out_candidates, key=lambda r: abs(r - r_lcfs_out))
                dsep = r_out - r_lcfs_out
                result["dRsep_outboard"] = None if abs(dsep) < 1e-4 else float(dsep)
            else:
                result["dRsep_outboard"] = None
        else:
            result["dRsep_outboard"] = None
        if result["dRsep_outboard"] is None:
            separatrix_r = separatrix.get("r")
            separatrix_z = separatrix.get("z")
            if separatrix_r is not None and separatrix_z is not None and lcfs_mid:
                r_sep = _midplane_radius(separatrix_r, separatrix_z, zmid)
                r_lcfs_out = max(lcfs_mid) if lcfs_mid else None
                if r_sep is not None and r_lcfs_out is not None:
                    dsep = r_sep - r_lcfs_out
                    result["dRsep_outboard"] = None if abs(dsep) < 1e-4 else float(dsep)

        if wall_r is not None and wall_z is not None:
            wall_mid = _midplane_intersections(wall_r, wall_z, zmid)
            if wall_mid and lcfs_mid:
                r_wall_in = min(wall_mid)
                r_wall_out = max(wall_mid)
                r_lcfs_in = min(lcfs_mid)
                r_lcfs_out = max(lcfs_mid)
                result["inner_gap_wall"] = r_lcfs_in - r_wall_in
                result["outer_gap_wall"] = r_wall_out - r_lcfs_out
            else:
                result["inner_gap_wall"] = None
                result["outer_gap_wall"] = None

        strike_points: list[tuple[float, float]] = []
        if wall_r is not None and wall_z is not None:
            for contour in separatrix_contours:
                hits = _curve_intersections(contour.get("r"), contour.get("z"), wall_r, wall_z)
                strike_points.extend(hits)
        if strike_points:
            rs, zs = zip(*strike_points)
            result["rstrike"] = np.array(rs)
            result["zstrike"] = np.array(zs)
        else:
            result["rstrike"] = None
            result["zstrike"] = None
    else:
        result["dRsep_outboard"] = None
        result["inner_gap_wall"] = None
        result["outer_gap_wall"] = None
        result["rstrike"] = None
        result["zstrike"] = None

    return result


def plot_equilibrium_matplotlib(
    eq_data: dict[str, Any],
    *,
    show_grid: bool = False,
    show_sampled_contours: bool = True,
    show_time_annotation: bool = False,
    show_wall: bool = True,
    show_coils: bool = False,
    show_xpoint_zoom: bool = False,
    zoom_contour_spline: bool = False,
    xpoint_marker: str = "o",
    show_profiles: bool | None = None,
    lcfs_mode: str = "contours",
    lcfs_contours: int = 6,
    lcfs_patch_in_zoom: bool = False,
    lcfs_patch_show_branches: bool = False,
    lcfs_patch_method: str = "parametric_spline",
    lcfs_patch_r_in_cells: float = 2.5,
    lcfs_patch_r_out_cells: float = 7.0,
    lcfs_patch_poly_order: int = 4,
    ne_scale_factor: float = 1.0,
) -> plt.Figure:
    """Render equilibrium data using Matplotlib."""
    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    profiles = eq_data.get("profiles", {})

    # Use pre-computed postprocess when available (e.g. from interpreter with
    # xpoint_method/lcfs_method); otherwise compute with legacy defaults
    postprocess = eq_data.get("postprocess") or postprocess_equilibrium(eq_data)

    def _profiles_available(profile_map: dict[str, Any]) -> bool:
        if not profile_map:
            return False
        for key in ("q", "p", "j", "f", "ffprime", "pprime", "ne", "te"):
            if key not in profile_map:
                continue
            values = profile_map.get(key)
            if values is None:
                continue
            try:
                if np.size(values) > 0:
                    return True
            except Exception:
                return True
        return False

    if show_profiles is None:
        show_profiles = _profiles_available(profiles)

    if show_profiles:
        fig = plt.figure(figsize=(13, 8))
        grid = fig.add_gridspec(2, 2, width_ratios=[1.8, 1.0], height_ratios=[1.0, 1.0])
        ax_flux = fig.add_subplot(grid[:, 0])
        ax_profiles = fig.add_subplot(grid[0, 1])
        ax_plasma = fig.add_subplot(grid[1, 1])
    else:
        fig = plt.figure(figsize=(8, 8))
        grid = fig.add_gridspec(1, 1)
        ax_flux = fig.add_subplot(grid[0, 0])
        ax_profiles = None
        ax_plasma = None
    ax_summary = None

    if psirz is not None and rgrid is not None and zgrid is not None:
        rr, zz = np.meshgrid(rgrid, zgrid)
        psi_min = float(np.nanmin(psirz))
        psi_max = float(np.nanmax(psirz))
        psi_range = psi_max - psi_min
        vmin = psi_min + 0.05 * psi_range
        vmax = psi_max - 0.05 * psi_range
        mesh = ax_flux.pcolormesh(
            rr,
            zz,
            psirz,
            cmap="viridis",
            shading="nearest",
            vmin=vmin,
            vmax=vmax,
            edgecolors="none",
            linewidth=0,
        )
        cbar = fig.colorbar(mesh, ax=ax_flux, label=r"$\Psi(R,Z)$")
        cbar.formatter = FuncFormatter(lambda x, pos: f"{x:.3f}")
        cbar.update_ticks()
        r0 = postprocess.get("R0")
        a = postprocess.get("a")
        kappa = postprocess.get("kappa")
        delta = postprocess.get("delta_avg")
        def _fmt2(val: float | None) -> str:
            if val is None:
                return "NA"
            return f"{val:.2f}"

        def _fmt3(val: float | None) -> str:
            if val is None:
                return "NA"
            return f"{val:.3f}"

        q0_val = eq_data.get("q0")
        q95_val = eq_data.get("q95")

        shot_id = eq_data.get("shot")
        run_id = eq_data.get("run_id")
        title_parts = [
            rf"$R_0={_fmt2(r0)}$",
            rf"$a={_fmt2(a)}$",
            rf"$\kappa={_fmt2(kappa)}$",
            rf"$\delta={_fmt2(delta)}$",
            rf"$dR_{{sep}}={_fmt3(postprocess.get('dRsep_outboard'))}$",
            rf"$q_0={_fmt2(q0_val)}$",
            rf"$q_{{95}}={_fmt2(q95_val)}$",
        ]
        title_text = ", ".join(title_parts)
        ax_flux.set_title(title_text, fontsize=10)
        ax_flux.set_xlabel("R [m]")
        ax_flux.set_ylabel("Z [m]")
        ax_flux.set_aspect("equal", adjustable="box")
        if show_time_annotation:
            time_str = _format_time_ms(eq_data)
            if time_str:
                ax_flux.text(
                    0.02,
                    0.98,
                    time_str,
                    transform=ax_flux.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="black",
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.5},
                )
        if show_grid:
            for r in rgrid:
                ax_flux.axvline(r, color="white", linewidth=0.3, alpha=0.25, zorder=2)
            for z in zgrid:
                ax_flux.axhline(z, color="white", linewidth=0.3, alpha=0.25, zorder=2)

        if lcfs_mode == "contours":
            psi_axis = postprocess.get("psiaxis")
            psi_sep = postprocess.get("psi_sep")
            if psi_axis is not None and psi_sep is not None and psi_axis != psi_sep:
                lo, hi = sorted([float(psi_axis), float(psi_sep)])
                if lcfs_contours < 2:
                    levels = [lo + 0.5 * (hi - lo)]
                else:
                    levels = np.linspace(lo, hi, lcfs_contours + 2)[1:-1]
                ax_flux.contour(
                    rr,
                    zz,
                    psirz,
                    levels=levels,
                    colors=["white"],
                    linewidths=1.0,
                    linestyles="--",
                    zorder=6,
                )
        if show_wall:
            wall_r = postprocess.get("wall_r")
            wall_z = postprocess.get("wall_z")
            if wall_r is not None and wall_z is not None:
                ax_flux.plot(
                    wall_r,
                    wall_z,
                    color="gray",
                    linewidth=1.0,
                    linestyle="-",
                    label="Wall",
                    zorder=4,
                )
        separatrix_contours = postprocess.get("separatrix_contours", [])
        for idx, contour in enumerate(separatrix_contours):
            sep_r = contour.get("r")
            sep_z = contour.get("z")
            if sep_r is None or sep_z is None:
                continue
            ax_flux.plot(
                sep_r,
                sep_z,
                color="red",
                linewidth=1.2,
                linestyle="-",
                label="Separatrix" if idx == 0 else None,
                zorder=7,
            )
        axis_r = postprocess.get("axis_r", eq_data.get("rmag"))
        axis_z = postprocess.get("axis_z", eq_data.get("zmag"))
        if axis_r is not None and axis_z is not None:
            ax_flux.plot(
                axis_r,
                axis_z,
                marker="o",
                markersize=6,
                markerfacecolor="none",
                markeredgecolor="white",
                markeredgewidth=1.5,
                linestyle="None",
                label="Axis",
                zorder=10,
            )
        for xpt in postprocess.get("xpoints", []):
            mfc = "none" if xpoint_marker == "o" else "magenta"
            ax_flux.plot(
                xpt["r"],
                xpt["z"],
                marker=xpoint_marker,
                markersize=14,
                markeredgewidth=2.5,
                color="magenta",
                markerfacecolor=mfc,
                linestyle="None",
                label="X-point",
                zorder=8,
            )
        if show_wall:
            rstrike = postprocess.get("rstrike")
            zstrike = postprocess.get("zstrike")
            if rstrike is not None and zstrike is not None:
                ax_flux.plot(
                    rstrike,
                    zstrike,
                    marker=".",
                    markersize=8,
                    color="black",
                    linestyle="None",
                    label="Strike",
                    zorder=9,
                )
        if show_sampled_contours and psirz is not None and rgrid is not None and zgrid is not None:
            sample_levels: list[float] = []
            psi_sep_plot = postprocess.get("psi_sep")
            if psi_sep_plot is not None and not np.isnan(psi_sep_plot):
                sample_levels.append(float(psi_sep_plot))
            for xpt in postprocess.get("xpoints", []):
                psi_x = xpt.get("psi")
                if psi_x is not None and not np.isnan(psi_x):
                    sample_levels.append(float(psi_x))
            if not sample_levels:
                offsets = [-0.04, -0.02, 0.02, 0.04]
                for xpt in postprocess.get("xpoints", []):
                    for dr in offsets:
                        for dz in offsets:
                            psi_sample = _bilinear_interpolate(psirz, rgrid, zgrid, xpt["r"] + dr, xpt["z"] + dz)
                            if psi_sample is not None:
                                sample_levels.append(psi_sample)
            if sample_levels:
                sample_levels = sorted(set(sample_levels))
                ax_flux.contour(
                    rr,
                    zz,
                    psirz,
                    levels=sample_levels,
                    colors=["white"],
                    linewidths=0.6,
                    linestyles="--",
                    zorder=6,
                )
        # LCFS: plot last with highest zorder so it's visible on top
        lcfs_r = postprocess.get("lcfs_r")
        lcfs_z = postprocess.get("lcfs_z")
        if lcfs_r is not None and lcfs_z is not None and lcfs_r.size > 0 and lcfs_z.size > 0:
            ax_flux.plot(
                lcfs_r,
                lcfs_z,
                color="yellow",
                linewidth=2,
                linestyle="-",
                label="LCFS",
                zorder=20,
            )
        # Avoid duplicate legend entries for multiple X-points
        handles, labels = ax_flux.get_legend_handles_labels()
        seen = set()
        unique = []
        for h, l in zip(handles, labels):
            if l not in seen:
                unique.append((h, l))
                seen.add(l)
        if unique:
            ax_flux.legend([h for h, _ in unique], [l for _, l in unique], loc="upper right", fontsize=8)

        # Zoomed windows around each X-point (pcolormap, contours, X-point marker)
        # Note: Contours can miss the X-point marker because (1) X-point is at a grid
        # vertex while contour vertices lie on cell edges (linear interpolation), and
        # (2) the true X-point (where grad psi=0) is typically between grid points.
        if show_xpoint_zoom and postprocess.get("xpoints"):
            psi_sep = postprocess.get("psi_sep")
            psi_range = psi_max - psi_min
            delta_psi = max(psi_range * 0.02, 1e-5) if psi_range > 0 else 1e-5
            zoom_locs = ["lower right", "lower left", "upper right", "upper left"]
            for idx, xpt in enumerate(postprocess["xpoints"]):
                loc = zoom_locs[idx % len(zoom_locs)]
                r0 = xpt["r"]
                z0 = xpt["z"]
                half_r, half_z = 0.08, 0.10
                rmin = r0 - half_r
                rmax = r0 + half_r
                zmin = z0 - half_z
                zmax = z0 + half_z

                ax_zoom = inset_axes(ax_flux, width="20%", height="20%", loc=loc, borderpad=0.8)
                ax_zoom.set_title(f"X-point {idx + 1} zoom", fontsize=6)
                rmask = (rgrid >= rmin) & (rgrid <= rmax)
                zmask = (zgrid >= zmin) & (zgrid <= zmax)
                r_local = rgrid[rmask]
                z_local = zgrid[zmask]
                if r_local.size > 1 and z_local.size > 1:
                    psirz_local = psirz[np.ix_(zmask, rmask)]
                    rr_local, zz_local = np.meshgrid(r_local, z_local)
                    vmin_local = float(np.nanmin(psirz_local))
                    vmax_local = float(np.nanmax(psirz_local))
                    psi_span = vmax_local - vmin_local
                    eps = max(psi_span * 1e-6, 1e-12) if psi_span > 0 else 1e-12
                    psi_shift = psirz_local - vmin_local + eps
                    norm = LogNorm(vmin=eps, vmax=psi_span + eps)
                    ax_zoom.pcolormesh(
                        rr_local,
                        zz_local,
                        psi_shift,
                        cmap="jet",
                        shading="nearest",
                        norm=norm,
                        edgecolors="none",
                        linewidth=0,
                    )
                    # Series of contours spanning the entire psi field in the zoom
                    n_contours = 60
                    levels = np.linspace(vmin_local, vmax_local, n_contours)
                    if zoom_contour_spline:
                        _plot_contours_on_axes(
                            ax_zoom,
                            rr_local,
                            zz_local,
                            psirz_local,
                            levels,
                            use_spline=True,
                            color="white",
                            linewidth=0.4,
                            linestyle="-",
                            alpha=0.7,
                        )
                    else:
                        ax_zoom.contour(
                            rr_local,
                            zz_local,
                            psirz_local,
                            levels=levels,
                            colors="white",
                            linewidths=[0.4],
                            linestyles=["-"],
                            alpha=0.7,
                        )
                    # Highlight the separatrix contour at psi_x (yellow)
                    psi_x = xpt.get("psi", psi_sep)
                    if psi_x is not None and not np.isnan(psi_x):
                        if lcfs_patch_in_zoom or lcfs_patch_show_branches:
                            # Use contour(s) at psi_x that pass through THIS X-point.
                            # In multi-X-point, 2 contours may cross at this X → ingest both,
                            # remove core points → 4 segments.
                            lcfs_r, lcfs_z = None, None
                            contours_at_psi = _contour_path_at_level(
                                rgrid, zgrid, psirz, float(psi_x),
                                upsample_factor=_CONTOUR_UPSAMPLE_FACTOR,
                            )
                            if contours_at_psi:
                                dr = float(np.median(np.diff(rgrid)))
                                dz = float(np.median(np.diff(zgrid)))
                                tol = 2.0 * max(abs(dr), abs(dz))
                                matches = [
                                    c for c in contours_at_psi
                                    if c.shape[0] > 10
                                    and float(np.min(np.hypot(c[:, 0] - xpt["r"], c[:, 1] - xpt["z"]))) <= tol
                                ]
                                if not matches:
                                    matches = [_closest_path_to_points(contours_at_psi, [(float(xpt["r"]), float(xpt["z"]))])]
                                    matches = [m for m in matches if m is not None and m.shape[0] > 10]
                                if matches:
                                    if len(matches) >= 2:
                                        lcfs_r = np.concatenate([m[:, 0] for m in matches])
                                        lcfs_z = np.concatenate([m[:, 1] for m in matches])
                                    else:
                                        lcfs_r, lcfs_z = matches[0][:, 0], matches[0][:, 1]
                            if lcfs_r is None or lcfs_z is None:
                                lcfs_r = postprocess.get("lcfs_r")
                                lcfs_z = postprocess.get("lcfs_z")
                            if lcfs_r is not None and lcfs_z is not None and lcfs_r.size > 10:
                                from transpai.lcfs_xpoint_patcher import patch_lcfs_near_xpoint
                                dr = float(np.median(np.diff(rgrid)))
                                dz = float(np.median(np.diff(zgrid)))
                                patched = patch_lcfs_near_xpoint(
                                    np.asarray(lcfs_r), np.asarray(lcfs_z),
                                    float(xpt["r"]), float(xpt["z"]),
                                    r_in_cells=lcfs_patch_r_in_cells,
                                    r_out_cells=lcfs_patch_r_out_cells,
                                    core_exclude_cells=1.0,
                                    blend_width_cells=1.5,
                                    method=lcfs_patch_method,
                                    poly_order=lcfs_patch_poly_order,
                                    grid_dR=dr,
                                    grid_dZ=dz,
                                )
                                branches = patched.get("branches_phys")
                                label_points = patched.get("label_points")
                                if lcfs_patch_show_branches and branches is not None:
                                    ax_zoom.contour(rr_local, zz_local, psirz_local, levels=[psi_x], colors=["yellow"], linewidths=[0.6], linestyles=["-"], alpha=0.5, zorder=7)
                                    for i, (br, color) in enumerate(zip(branches, ["cyan", "lime", "orange", "magenta"])):
                                        if br.shape[0] > 0:
                                            ax_zoom.scatter(br[:, 0], br[:, 1], c=color, s=12, zorder=9, label=["N", "S", "E", "W"][i], edgecolors="white", linewidths=0.3)
                                    if label_points is not None:
                                        for lbl, (r_pt, z_pt) in label_points.items():
                                            if rmin <= r_pt <= rmax and zmin <= z_pt <= zmax:
                                                ax_zoom.text(r_pt, z_pt, lbl, fontsize=9, fontweight="bold", ha="center", va="center", color="white", zorder=11, path_effects=[patheffects.withStroke(linewidth=2, foreground="black")])
                                    if patched.get("success"):
                                        connector_pts = patched.get("connector_points_phys")
                                        if connector_pts is not None:
                                            # Plot N-S and E-W connectors separately (not full patched polyline)
                                            for key, pts in connector_pts.items():
                                                if key == "intersection":
                                                    continue
                                                if pts.shape[0] > 1:
                                                    in_z = (pts[:, 0] >= rmin) & (pts[:, 0] <= rmax) & (pts[:, 1] >= zmin) & (pts[:, 1] <= zmax)
                                                    if np.any(in_z):
                                                        color = "blue" if key == "ns" else "orange"
                                                        ax_zoom.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.4, linestyle="-", zorder=8, label=f"{key.upper()} connector")
                                        else:
                                            Rp, Zp = patched["R_patched"], patched["Z_patched"]
                                            in_zoom = (Rp >= rmin) & (Rp <= rmax) & (Zp >= zmin) & (Zp <= zmax)
                                            if np.any(in_zoom):
                                                ax_zoom.plot(Rp, Zp, color="orange", linewidth=1.4, linestyle="-", zorder=8, label="N-S, E-W connectors")
                                    # Plot connectors when success=False but we have them (e.g. overflow produced NaN)
                                    connector_pts = patched.get("connector_points_phys")
                                    if connector_pts is not None and not patched.get("success"):
                                        for key, pts in connector_pts.items():
                                            if key == "intersection":
                                                continue
                                            if pts.shape[0] > 1:
                                                in_z = (pts[:, 0] >= rmin) & (pts[:, 0] <= rmax) & (pts[:, 1] >= zmin) & (pts[:, 1] <= zmax)
                                                if np.any(in_z):
                                                    color = "blue" if key == "ns" else "orange"
                                                    ax_zoom.plot(pts[:, 0], pts[:, 1], color=color, linewidth=1.4, linestyle="-", zorder=8, label=f"{key.upper()} connector")
                                    # Polynomial intersection (always when we have branches)
                                    r_int = patched.get("Rx_refined")
                                    z_int = patched.get("Zx_refined")
                                    if r_int is None or z_int is None or not (np.isfinite(r_int) and np.isfinite(z_int)):
                                        # Fallback: compute from connector curves when fit produced NaN (overflow)
                                        if connector_pts is not None:
                                            ns_pts = connector_pts.get("ns")
                                            ew_pts = connector_pts.get("ew")
                                            if ns_pts is not None and ew_pts is not None and ns_pts.shape[0] >= 2 and ew_pts.shape[0] >= 2:
                                                if np.all(np.isfinite(ns_pts)) and np.all(np.isfinite(ew_pts)):
                                                    hits = _curve_intersections(
                                                        ns_pts[:, 0], ns_pts[:, 1],
                                                        ew_pts[:, 0], ew_pts[:, 1],
                                                    )
                                                    if hits:
                                                        rx0, zx0 = float(xpt["r"]), float(xpt["z"])
                                                        best = min(hits, key=lambda h: (h[0] - rx0) ** 2 + (h[1] - zx0) ** 2)
                                                        r_int, z_int = best[0], best[1]
                                        if r_int is None or z_int is None or not (np.isfinite(r_int) and np.isfinite(z_int)):
                                            # Last resort: use X-point location
                                            r_int, z_int = float(xpt["r"]), float(xpt["z"])
                                    if r_int is not None and z_int is not None and np.isfinite(r_int) and np.isfinite(z_int):
                                        margin = 0.02
                                        if (rmin - margin <= r_int <= rmax + margin and
                                                zmin - margin <= z_int <= zmax + margin):
                                            ax_zoom.plot(r_int, z_int, marker="x", color="black", markersize=5, markeredgewidth=1.2, zorder=12, label="polynomial intersection")
                                    connector_pts = patched.get("connector_points_phys")
                                    if connector_pts is not None:
                                        colors = {"ns": "blue", "ew": "orange"}
                                        for key, pts in connector_pts.items():
                                            if key == "intersection":
                                                continue  # Already plotted from Rx_refined above
                                            if pts.shape[0] > 0:
                                                in_z = (pts[:, 0] >= rmin) & (pts[:, 0] <= rmax) & (pts[:, 1] >= zmin) & (pts[:, 1] <= zmax)
                                                if np.any(in_z):
                                                    ax_zoom.scatter(pts[:, 0], pts[:, 1], c=colors.get(key, "gray"), s=6, zorder=9, alpha=0.8, label=f"{key.upper()} connector")
                                elif patched.get("success") and not lcfs_patch_show_branches:
                                    Rp, Zp = patched["R_patched"], patched["Z_patched"]
                                    in_zoom = (Rp >= rmin) & (Rp <= rmax) & (Zp >= zmin) & (Zp <= zmax)
                                    if np.any(in_zoom):
                                        ax_zoom.plot(Rp, Zp, color="yellow", linewidth=1.2, linestyle="-", zorder=8)
                                    else:
                                        ax_zoom.contour(rr_local, zz_local, psirz_local, levels=[psi_x], colors=["yellow"], linewidths=[1.2], linestyles=["-"])
                                else:
                                    ax_zoom.contour(rr_local, zz_local, psirz_local, levels=[psi_x], colors=["yellow"], linewidths=[1.2], linestyles=["-"])
                            else:
                                ax_zoom.contour(rr_local, zz_local, psirz_local, levels=[psi_x], colors=["yellow"], linewidths=[1.2], linestyles=["-"])
                        elif zoom_contour_spline:
                            _plot_contours_on_axes(
                                ax_zoom,
                                rr_local,
                                zz_local,
                                psirz_local,
                                [psi_x],
                                use_spline=True,
                                color="yellow",
                                linewidth=1.2,
                                linestyle="-",
                            )
                        else:
                            ax_zoom.contour(
                                rr_local,
                                zz_local,
                                psirz_local,
                                levels=[psi_x],
                                colors=["yellow"],
                                linewidths=[1.2],
                                linestyles=["-"],
                            )
                else:
                    ax_zoom.pcolormesh(rr, zz, psirz, cmap="viridis", shading="nearest", edgecolors="none", linewidth=0)
                # Thin cross at X-point location
                cross_len = 0.08 * min(half_r, half_z)
                rx, zx = xpt["r"], xpt["z"]
                ax_zoom.plot(
                    [rx - cross_len, rx + cross_len],
                    [zx, zx],
                    color="magenta",
                    linewidth=0.5,
                    linestyle="-",
                    zorder=10,
                )
                ax_zoom.plot(
                    [rx, rx],
                    [zx - cross_len, zx + cross_len],
                    color="magenta",
                    linewidth=0.5,
                    linestyle="-",
                    zorder=10,
                )
                ax_zoom.set_xlim(rmin, rmax)
                ax_zoom.set_ylim(zmin, zmax)
                ax_zoom.set_aspect("equal")
                ax_zoom.set_xticks([])
                ax_zoom.set_yticks([])

    else:
        ax_flux.text(0.5, 0.5, "PSIRZ not available", ha="center", va="center")

    if show_profiles and ax_profiles is not None and ax_plasma is not None:
        shot_id = eq_data.get("shot")
        run_id = eq_data.get("run_id")
        if shot_id and run_id:
            ax_profiles.set_title(rf"${shot_id}_\mathbf{{{run_id}}}$: Flux Profiles")
        else:
            ax_profiles.set_title("Flux Profiles")
        axis = profiles.get("axis")
        axis_label = profiles.get("axis_label", "index")
        if axis is None:
            axis = np.arange(1)
        profile_labels = []
        q_labels = []
        ax_profiles_right = ax_profiles.twinx()
        for key, label, color in (
            ("p", r"$p$", "tab:orange"),
            ("j", r"$j$", "tab:green"),
            ("f", r"$f$", "tab:cyan"),
            ("ffprime", r"$ff'$", "tab:red"),
            ("pprime", r"$p'$", "tab:purple"),
        ):
            if key in profiles:
                axis_use = profiles.get("axis_map", {}).get(key, axis)
                ax_profiles.plot(axis_use, profiles[key], label=label, color=color)
                profile_labels.append(label)
        if "q" in profiles:
            axis_use = profiles.get("axis_map", {}).get("q", axis)
            ax_profiles_right.plot(axis_use, profiles["q"], label="q", color="tab:blue")
            q_labels.append("q")
        if not profile_labels:
            ax_profiles.text(0.5, 0.5, "No q/p/j/f or ffprime/pprime profiles", ha="center", va="center")
        ax_profiles.set_xlabel(r"$\psi_N$")
        if profile_labels:
            ax_profiles.set_ylabel(", ".join(profile_labels))
            ax_profiles.yaxis.set_major_formatter(FuncFormatter(lambda y, _pos: f"{y:.1e}"))
        if q_labels:
            ax_profiles_right.set_ylabel(r"$q$")
        if profile_labels or q_labels:
            handles_left, labels_left = ax_profiles.get_legend_handles_labels()
            handles_right, labels_right = ax_profiles_right.get_legend_handles_labels()
            ax_profiles.legend(
                handles_left + handles_right,
                labels_left + labels_right,
                loc="best",
                fontsize=8,
            )

        if shot_id and run_id:
            ax_plasma.set_title(rf"${shot_id}_\mathbf{{{run_id}}}$: Flux-Averaged Profiles")
        else:
            ax_plasma.set_title("Flux-Averaged Profiles")
        plasma_labels = []
        te_labels = []
        ax_plasma_right = ax_plasma.twinx()
        if "ne" in profiles:
            axis_use = profiles.get("axis_map", {}).get("ne", axis)
            ne_vals = np.asarray(profiles["ne"]) * ne_scale_factor
            ax_plasma.plot(axis_use, ne_vals, label=r"$n_e$", color="tab:blue")
            plasma_labels.append("ne")
        if "te" in profiles:
            axis_use = profiles.get("axis_map", {}).get("te", axis)
            ax_plasma_right.plot(axis_use, profiles["te"], label=r"$T_e$", color="tab:orange")
            te_labels.append("Te")
        if not plasma_labels:
            ax_plasma.text(0.5, 0.5, "No ne/Te profiles", ha="center", va="center")
        ax_plasma.set_xlabel(r"$\psi_N$")
        if plasma_labels:
            ax_plasma.set_ylabel(r"$n_e$ [m$^{-3}$]")
        if te_labels:
            ax_plasma_right.set_ylabel(r"$T_e$ [eV]")
        if plasma_labels or te_labels:
            handles_left, labels_left = ax_plasma.get_legend_handles_labels()
            handles_right, labels_right = ax_plasma_right.get_legend_handles_labels()
            ax_plasma.legend(
                handles_left + handles_right,
                labels_left + labels_right,
                loc="best",
                fontsize=8,
            )
        if show_time_annotation:
            time_str = _format_time_ms(eq_data)
            if time_str:
                ax_plasma.text(
                    0.02,
                    0.95,
                    time_str,
                    transform=ax_plasma.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="black",
                    bbox={"facecolor": "#d9d9d9", "alpha": 0.9, "edgecolor": "black", "pad": 1.2},
                )

    if ax_summary is not None:
        ax_summary.axis("off")

    fig.tight_layout()
    return fig


def plot_profiles_only_matplotlib(
    eq_data: dict[str, Any],
    *,
    show_time_annotation: bool = False,
    ne_scale_factor: float = 1.0,
) -> plt.Figure:
    """Render profile panels (flux + plasma) only."""
    fig = plt.figure(figsize=(8, 6))
    grid = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0])

    profiles = eq_data.get("profiles", {})
    ax_profiles = fig.add_subplot(grid[0, 0])
    ax_plasma = fig.add_subplot(grid[1, 0])

    axis = profiles.get("axis")
    axis_label = profiles.get("axis_label", "index")
    if axis is None:
        axis = np.arange(1)
    profile_labels = []
    q_labels = []
    ax_profiles_right = ax_profiles.twinx()
    shot_id = eq_data.get("shot")
    run_id = eq_data.get("run_id")
    if shot_id and run_id:
        ax_profiles.set_title(rf"${shot_id}_\mathbf{{{run_id}}}$: Flux Profiles")
    else:
        ax_profiles.set_title("Flux Profiles")
    for key, label, color in (
        ("p", r"$p$", "tab:orange"),
        ("j", r"$j$", "tab:green"),
        ("f", r"$f$", "tab:cyan"),
        ("ffprime", r"$ff'$", "tab:red"),
        ("pprime", r"$p'$", "tab:purple"),
    ):
        if key in profiles:
            axis_use = profiles.get("axis_map", {}).get(key, axis)
            ax_profiles.plot(axis_use, profiles[key], label=label, color=color)
            profile_labels.append(label)
    if "q" in profiles:
        axis_use = profiles.get("axis_map", {}).get("q", axis)
        ax_profiles_right.plot(axis_use, profiles["q"], label="q", color="tab:blue")
        q_labels.append("q")
    if not profile_labels:
        ax_profiles.text(0.5, 0.5, "No q/p/j/f or ffprime/pprime profiles", ha="center", va="center")
    ax_profiles.set_xlabel(r"$\psi_N$")
    if profile_labels:
        ax_profiles.set_ylabel(", ".join(profile_labels))
        ax_profiles.yaxis.set_major_formatter(FuncFormatter(lambda y, _pos: f"{y:.1e}"))
    if q_labels:
        ax_profiles_right.set_ylabel(r"$q$")
    if profile_labels or q_labels:
        handles_left, labels_left = ax_profiles.get_legend_handles_labels()
        handles_right, labels_right = ax_profiles_right.get_legend_handles_labels()
        ax_profiles.legend(
            handles_left + handles_right,
            labels_left + labels_right,
            loc="best",
            fontsize=8,
        )

    if shot_id and run_id:
        ax_plasma.set_title(rf"${shot_id}_\mathbf{{{run_id}}}$: Flux-Averaged Profiles")
    else:
        ax_plasma.set_title("Flux-Averaged Profiles")
    plasma_labels = []
    te_labels = []
    ax_plasma_right = ax_plasma.twinx()
    if "ne" in profiles:
        axis_use = profiles.get("axis_map", {}).get("ne", axis)
        ne_vals = np.asarray(profiles["ne"]) * ne_scale_factor
        ax_plasma.plot(axis_use, ne_vals, label=r"$n_e$", color="tab:blue")
        plasma_labels.append("ne")
    if "te" in profiles:
        axis_use = profiles.get("axis_map", {}).get("te", axis)
        ax_plasma_right.plot(axis_use, profiles["te"], label=r"$T_e$", color="tab:orange")
        te_labels.append("Te")
    if not plasma_labels:
        ax_plasma.text(0.5, 0.5, "No ne/Te profiles", ha="center", va="center")
    ax_plasma.set_xlabel(r"$\psi_N$")
    if plasma_labels:
        ax_plasma.set_ylabel(r"$n_e$ [m$^{-3}$]")
    if te_labels:
        ax_plasma_right.set_ylabel(r"$T_e$ [eV]")
    if plasma_labels or te_labels:
        handles_left, labels_left = ax_plasma.get_legend_handles_labels()
        handles_right, labels_right = ax_plasma_right.get_legend_handles_labels()
        ax_plasma.legend(
            handles_left + handles_right,
            labels_left + labels_right,
            loc="best",
            fontsize=8,
        )
    if show_time_annotation:
        time_str = _format_time_ms(eq_data)
        if time_str:
            ax_plasma.text(
                0.02,
                0.95,
                time_str,
                transform=ax_plasma.transAxes,
                ha="left",
                va="top",
                fontsize=8,
                color="black",
                bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none", "pad": 1.2},
            )

    fig.tight_layout()
    return fig


def plot_equilibrium_holoviews(eq_data: dict[str, Any]) -> Any:
    """Render equilibrium data using Holoviews, if available."""
    import holoviews as hv

    hv.extension("bokeh", logo=False)
    psirz = eq_data.get("psirz")
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")

    if psirz is None or rgrid is None or zgrid is None:
        return hv.Text(0.5, 0.5, "PSIRZ not available")

    image = hv.Image((rgrid, zgrid, psirz), kdims=["R", "Z"], vdims=["PSI"]).opts(
        colorbar=True, cmap="Viridis", title="Poloidal Flux (PSIRZ)"
    )
    mid_z = psirz.shape[0] // 2
    mid_r = psirz.shape[1] // 2
    slice_r = hv.Curve((np.arange(psirz.shape[1]), psirz[mid_z, :]), "R index", "PSI").opts(
        title="Flux slice (Z mid)"
    )
    slice_z = hv.Curve((np.arange(psirz.shape[0]), psirz[:, mid_r]), "Z index", "PSI").opts(
        title="Flux slice (R mid)"
    )

    summary = "\n".join(
        [f"{key}: {eq_data.get(key)}" for key in ("time", "rmag", "zmag", "rcentr", "bcentr", "psimag", "psilim", "ip", "q0", "q95")]
    )
    summary_text = hv.Text(0.5, 0.5, summary).opts(title="Parameter Summary")

    return (image + slice_r + slice_z + summary_text).cols(2)


def plot_equilibrium(eq_data: dict[str, Any], backend: str = "auto") -> Any:
    """Render equilibrium data with Matplotlib or Holoviews."""
    backend = backend.lower()
    if backend in ("holoviews", "auto"):
        try:
            return plot_equilibrium_holoviews(eq_data)
        except Exception:
            if backend == "holoviews":
                raise

    return plot_equilibrium_matplotlib(eq_data)


def show_visualization(viz: Any) -> None:
    """Display a visualization object produced by plot_equilibrium."""
    if hasattr(viz, "show"):
        viz.show()
        return

    if isinstance(viz, plt.Figure):
        plt.show()


def _global_psirz_range(eq_data_list: Iterable[dict[str, Any]]) -> tuple[float, float]:
    values = []
    for eq in eq_data_list:
        psirz = eq.get("psirz")
        if psirz is not None:
            values.append((float(np.nanmin(psirz)), float(np.nanmax(psirz))))
    if not values:
        raise ValueError("No PSIRZ data available for animation.")
    vmin = min(val[0] for val in values)
    vmax = max(val[1] for val in values)
    return vmin, vmax


def create_equilibrium_animation(
    eq_data_list: list[dict[str, Any]],
    labels: list[str] | None = None,
    *,
    fps: int = 6,
    bitrate: int = 5000,
) -> tuple[animation.FuncAnimation, plt.Figure]:
    """Create a Matplotlib animation for a list of equilibrium frames."""
    if not eq_data_list:
        raise ValueError("eq_data_list is empty.")

    vmin, vmax = _global_psirz_range(eq_data_list)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")

    first = eq_data_list[0]
    psirz = first.get("psirz")
    rgrid = first.get("rgrid")
    zgrid = first.get("zgrid")
    if psirz is None or rgrid is None or zgrid is None:
        data = np.zeros((10, 10))
        extent = (0, 1, 0, 1)
    else:
        data = psirz
        extent = (float(rgrid.min()), float(rgrid.max()), float(zgrid.min()), float(zgrid.max()))

    image = ax.imshow(
        data,
        origin="lower",
        extent=extent,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
    )
    fig.colorbar(image, ax=ax)
    title = ax.set_title("")
    overlay = ax.text(0.5, 0.5, "", ha="center", va="center", transform=ax.transAxes)

    def update(frame_index: int):
        eq = eq_data_list[frame_index]
        psirz_frame = eq.get("psirz")
        rgrid_frame = eq.get("rgrid")
        zgrid_frame = eq.get("zgrid")

        label = labels[frame_index] if labels and frame_index < len(labels) else f"Frame {frame_index + 1}"
        title.set_text(label)

        if psirz_frame is None or rgrid_frame is None or zgrid_frame is None:
            overlay.set_text("PSIRZ not available")
            return (image, title, overlay)

        overlay.set_text("")
        image.set_data(psirz_frame)
        extent_frame = (
            float(rgrid_frame.min()),
            float(rgrid_frame.max()),
            float(zgrid_frame.min()),
            float(zgrid_frame.max()),
        )
        image.set_extent(extent_frame)
        return (image, title, overlay)

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(eq_data_list),
        interval=int(1000 / fps),
        blit=False,
    )
    anim._transpsurge_bitrate = bitrate
    return anim, fig


def save_equilibrium_animation(
    anim: animation.FuncAnimation,
    output_path: Path,
    *,
    fps: int = 6,
    bitrate: int = 5000,
) -> Path:
    """Save the animation to MP4 using ffmpeg."""
    ffmpeg_path = _resolve_ffmpeg_path()
    if ffmpeg_path:
        plt.rcParams["animation.ffmpeg_path"] = ffmpeg_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(
        fps=fps,
        bitrate=bitrate,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p"],
    )
    anim.save(str(output_path), writer=writer)
    return output_path


def save_equilibrium_gif(
    anim: animation.FuncAnimation,
    output_path: Path,
    *,
    fps: int = 6,
) -> Path:
    """Save the animation to GIF using Pillow."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    speedup = 1.0 / 0.75  # 25% shorter frame duration
    writer = animation.PillowWriter(fps=fps * speedup)
    anim.save(str(output_path), writer=writer)
    return output_path


def _save_gif_from_frames(
    frame_paths: list[Path],
    output_path: Path,
    *,
    fps: int = 6,
    repeat_count: int = 1,
) -> Path:
    """Save a GIF from pre-rendered PNG frames."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to write GIFs from frames.") from exc
    if not frame_paths:
        raise ValueError("No frames available for GIF export.")
    images = []
    for frame_path in frame_paths:
        for _ in range(repeat_count):
            images.append(Image.open(frame_path).convert("RGB"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int((1000 / max(1, fps)) * 0.75)
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
    )
    return output_path


def _resolve_ffmpeg_path() -> str | None:
    ffmpeg_path = os.environ.get("FFMPEG_BINARY")
    if not ffmpeg_path:
        ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        try:
            import imageio_ffmpeg

            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_path = None
    return ffmpeg_path


def save_equilibrium_panel_animation(
    eq_data_list: list[dict[str, Any]],
    labels: list[str],
    output_path: Path,
    *,
    fps: int = 6,
    bitrate: int = 5000,
    show_time_annotation: bool = False,
    frame_hold: float = 0.0,
    save_gif: bool = False,
    frames_dir: Path | None = None,
    ne_scale_factor: float = 1.0,
) -> Path:
    """Render full-panel plots per frame and encode MP4."""
    if not eq_data_list:
        raise ValueError("eq_data_list is empty.")
    ffmpeg_path = _resolve_ffmpeg_path()
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg not found for panel animation.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if frames_dir is None:
        frames_dir = output_path.parent / f"{output_path.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []
    for idx, eq_data in enumerate(eq_data_list):
        fig = plot_equilibrium_matplotlib(
            eq_data,
            show_time_annotation=show_time_annotation,
            ne_scale_factor=ne_scale_factor,
        )
        frame_path = frames_dir / f"frame_{idx:04d}.png"
        fig.savefig(frame_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        frame_paths.append(frame_path)

    # Write a concat list for ffmpeg.
    repeat_count = 1
    if frame_hold > 0:
        repeat_count = max(1, int(round(frame_hold * fps)))
    list_path = frames_dir / "frames.txt"
    with list_path.open("w", encoding="utf-8") as handle:
        for frame_path in frame_paths:
            for _ in range(repeat_count):
                handle.write(f"file '{frame_path.as_posix()}'\n")

    cmd = [
        ffmpeg_path,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-r",
        str(fps),
        "-i",
        str(list_path),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        f"{bitrate}k",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    if save_gif:
        gif_path = output_path.with_suffix(".gif")
        _save_gif_from_frames(frame_paths, gif_path, fps=fps, repeat_count=repeat_count)
    return output_path


def save_profiles_panel_animation(
    eq_data_list: list[dict[str, Any]],
    labels: list[str],
    output_path: Path,
    *,
    fps: int = 6,
    bitrate: int = 5000,
    show_time_annotation: bool = False,
) -> Path:
    """Render profile-only plots per frame and encode MP4."""
    if not eq_data_list:
        raise ValueError("eq_data_list is empty.")
    ffmpeg_path = _resolve_ffmpeg_path()
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg not found for profile animation.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = output_path.parent / f"{output_path.stem}_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = []
    for idx, eq_data in enumerate(eq_data_list):
        fig = plot_profiles_only_matplotlib(eq_data, show_time_annotation=show_time_annotation)
        frame_path = frames_dir / f"frame_{idx:04d}.png"
        fig.savefig(frame_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        frame_paths.append(frame_path)

    list_path = frames_dir / "frames.txt"
    with list_path.open("w", encoding="utf-8") as handle:
        for frame_path in frame_paths:
            handle.write(f"file '{frame_path.as_posix()}'\n")

    cmd = [
        ffmpeg_path,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-r",
        str(fps),
        "-i",
        str(list_path),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        f"{bitrate}k",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path


def save_equilibrium_artifacts(
    eq_data_list: list[dict[str, Any]],
    labels: list[str],
    artifacts_dir: Path,
    *,
    base_name: str = "equilibria_first10",
    fps: int = 6,
    bitrate: int = 5000,
    save_gif: bool = True,
) -> dict[str, Path]:
    """Create and save MP4 (and optional GIF) animation artifacts."""
    anim, fig = create_equilibrium_animation(eq_data_list, labels, fps=fps, bitrate=bitrate)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = artifacts_dir / f"{base_name}.mp4"
    gif_path = artifacts_dir / f"{base_name}.gif"

    results: dict[str, Path] = {}
    results["mp4"] = save_equilibrium_animation(anim, mp4_path, fps=fps, bitrate=bitrate)
    if save_gif:
        results["gif"] = save_equilibrium_gif(anim, gif_path, fps=fps)

    plt.close(fig)
    return results
