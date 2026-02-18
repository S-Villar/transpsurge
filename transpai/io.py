"""I/O utilities for TRANSP and equilibrium data."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def _first_present(mapping: dict, keys: Sequence[str], default: float = 0.0) -> float:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return float(value)
    return float(default)


def _format_case_fields(
    case_id: Sequence[str] | str | None,
    shot_number: int | None,
    time_value: float | None,
) -> list[str]:
    if isinstance(case_id, (list, tuple)):
        fields = list(case_id)[:6]
    elif isinstance(case_id, str):
        fields = [case_id]
    else:
        time_ms = int(round(time_value * 1000)) if time_value is not None else 0
        fields = [
            "TRANSP",
            "GEQDSK",
            f"{shot_number or 0}",
            f"T{time_ms}MS",
            "",
            "",
        ]

    fields = [str(field) for field in fields]
    while len(fields) < 6:
        fields.append("")
    return [field[:8].ljust(8) for field in fields[:6]]


def _parse_geqdsk_header_line(line: str) -> tuple[list[str], int | None]:
    if not line:
        return (["" for _ in range(6)], None)
    case = [line[i : i + 8] for i in range(0, 48, 8)]
    rest = line[48:]
    idum = None
    if len(rest) >= 4:
        try:
            idum = int(rest[0:4])
        except ValueError:
            idum = None
    return (case, idum)


def _write_float_lines(handle, values: Iterable[float]) -> None:
    values_list = list(values)
    for start in range(0, len(values_list), 5):
        chunk = values_list[start : start + 5]
        handle.write("".join(f"{float(value):16.9E}" for value in chunk))
        handle.write("\n")


def _normalize_psirz(psirz: np.ndarray, nh: int, nw: int) -> np.ndarray:
    if psirz.ndim != 2:
        raise ValueError("psirz must be a 2D array")

    if psirz.shape == (nh, nw):
        return psirz
    if psirz.shape == (nw, nh):
        return psirz.T

    if psirz.size == nh * nw:
        return psirz.reshape((nh, nw))

    raise ValueError(
        f"psirz shape {psirz.shape} does not match (nh, nw)=({nh}, {nw})"
    )


def write_geqdsk_file(
    eq_data: dict,
    output_path: str | Path,
    shot_number: int | None = None,
    time_value: float | None = None,
    case_id: Sequence[str] | str | None = None,
    idum: int | None = None,
    header_like: str | Path | None = None,
    default_boundary_points: int = 100,
    default_limiter_points: int = 100,
) -> Path:
    """
    Write a GEQDSK equilibrium file from a TRANSP-style dictionary.

    This follows the GEQDSK format described in:
    https://w3.pppl.gov/ntcc/TORAY/G_EQDSK.pdf
    """
    rgrid = eq_data.get("rgrid")
    zgrid = eq_data.get("zgrid")
    psirz = eq_data.get("psirz")

    rgrid = np.asarray(rgrid) if rgrid is not None else np.asarray([])
    zgrid = np.asarray(zgrid) if zgrid is not None else np.asarray([])

    if rgrid.size == 0 or zgrid.size == 0:
        raise ValueError("rgrid and zgrid are required to write GEQDSK")
    if psirz is None:
        raise ValueError("psirz is required to write GEQDSK")

    rgrid = rgrid.astype(float)
    zgrid = zgrid.astype(float)
    psirz = np.asarray(psirz, dtype=float)

    nw = int(rgrid.size)
    nh = int(zgrid.size)
    psirz = _normalize_psirz(psirz, nh=nh, nw=nw)

    rleft = float(rgrid.min())
    rright = float(rgrid.max())
    zmin = float(zgrid.min())
    zmax = float(zgrid.max())
    rdim = rright - rleft
    zdim = zmax - zmin
    zmid = 0.5 * (zmax + zmin)

    rmaxis = _first_present(eq_data, ["rmag", "rmaxis", "RMAXIS"])
    zmaxis = _first_present(eq_data, ["zmag", "zmaxis", "ZMAXIS"])
    rcentr = _first_present(eq_data, ["rcentr", "RCENTR", "R0"], default=rmaxis)
    bcentr = _first_present(eq_data, ["bcentr", "BCENTR", "bt", "BT"])
    simag = _first_present(eq_data, ["psimag", "simag", "PSIMAG"])
    sibry = _first_present(eq_data, ["psilim", "sibry", "PSILIM"])
    current = _first_present(eq_data, ["ip", "current", "CURRENT"])

    fpol_value = eq_data.get("fpol")
    fpol = np.asarray(fpol_value if fpol_value is not None else [], dtype=float)
    if fpol.size != nw:
        fpol_value = bcentr * rcentr if bcentr and rcentr else 0.0
        fpol = np.full(nw, fpol_value, dtype=float)

    pres_value = eq_data.get("pres")
    pres = np.asarray(pres_value if pres_value is not None else [], dtype=float)
    if pres.size != nw:
        pres = np.zeros(nw, dtype=float)

    ffprim_value = eq_data.get("ffprim")
    ffprim = np.asarray(ffprim_value if ffprim_value is not None else [], dtype=float)
    if ffprim.size != nw:
        ffprim = np.zeros(nw, dtype=float)

    pprime_value = eq_data.get("pprime")
    pprime = np.asarray(pprime_value if pprime_value is not None else [], dtype=float)
    if pprime.size != nw:
        pprime = np.zeros(nw, dtype=float)

    qpsi_value = eq_data.get("qpsi")
    qpsi = np.asarray(qpsi_value if qpsi_value is not None else [], dtype=float)
    if qpsi.size != nw:
        q0 = eq_data.get("q0")
        q95 = eq_data.get("q95")
        if q0 is None and q95 is None:
            qpsi = np.ones(nw, dtype=float)
        else:
            q0 = float(q0) if q0 is not None else float(q95)
            q95 = float(q95) if q95 is not None else float(q0)
            qpsi = np.linspace(q0, q95, nw, dtype=float)

    rbbbs_value = eq_data.get("rbbbs")
    zbbbs_value = eq_data.get("zbbbs")
    if rbbbs_value is None and zbbbs_value is None:
        rbbbs_value = eq_data.get("boundary_r")
        zbbbs_value = eq_data.get("boundary_z")
    rbbbs = np.asarray(rbbbs_value if rbbbs_value is not None else [], dtype=float)
    zbbbs = np.asarray(zbbbs_value if zbbbs_value is not None else [], dtype=float)
    if rbbbs.size == 0 or zbbbs.size == 0:
        nbbbs = int(default_boundary_points)
        theta = np.linspace(0.0, 2.0 * np.pi, nbbbs, endpoint=False)
        r_center = rmaxis if rmaxis else 0.5 * (rleft + rright)
        z_center = zmaxis if zmaxis else zmid
        a = 0.5 * (rright - rleft)
        b = 0.5 * (zmax - zmin)
        rbbbs = r_center + 0.95 * a * np.cos(theta)
        zbbbs = z_center + 0.95 * b * np.sin(theta)
    else:
        nbbbs = int(min(rbbbs.size, zbbbs.size))
        rbbbs = rbbbs[:nbbbs]
        zbbbs = zbbbs[:nbbbs]

    rlim_value = eq_data.get("rlim")
    zlim_value = eq_data.get("zlim")
    if rlim_value is None and zlim_value is None:
        rlim_value = eq_data.get("wall_r")
        zlim_value = eq_data.get("wall_z")
    rlim = np.asarray(rlim_value if rlim_value is not None else [], dtype=float)
    zlim = np.asarray(zlim_value if zlim_value is not None else [], dtype=float)
    if rlim.size == 0 or zlim.size == 0:
        limitr = int(default_limiter_points)
        rlim = rbbbs[:limitr]
        zlim = zbbbs[:limitr]
    else:
        limitr = int(min(rlim.size, zlim.size))
        rlim = rlim[:limitr]
        zlim = zlim[:limitr]

    header_case = None
    header_idum = None
    if header_like is not None:
        header_path = Path(header_like)
        if header_path.exists():
            with header_path.open("r", encoding="ascii", errors="ignore") as handle:
                header_line = handle.readline()
            header_case, header_idum = _parse_geqdsk_header_line(header_line)

    if case_id is None and header_case is not None:
        case_fields = [field.ljust(8)[:8] for field in header_case]
    else:
        case_fields = _format_case_fields(case_id, shot_number, time_value)

    if idum is None:
        if header_idum is not None:
            idum_value = header_idum
        elif shot_number is not None and abs(int(shot_number)) <= 9999:
            idum_value = int(shot_number)
        else:
            idum_value = 0
    else:
        idum_value = int(idum)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="ascii") as handle:
        handle.write(
            f"{case_fields[0]}{case_fields[1]}{case_fields[2]}"
            f"{case_fields[3]}{case_fields[4]}{case_fields[5]}"
            f"{idum_value:4d}{nw:4d}{nh:4d}\n"
        )
        _write_float_lines(handle, [rdim, zdim, rcentr, rleft, zmid])
        _write_float_lines(handle, [rmaxis, zmaxis, simag, sibry, bcentr])
        _write_float_lines(handle, [current, simag, 0.0, rmaxis, 0.0])
        _write_float_lines(handle, [zmaxis, 0.0, sibry, 0.0, 0.0])
        _write_float_lines(handle, fpol)
        _write_float_lines(handle, pres)
        _write_float_lines(handle, ffprim)
        _write_float_lines(handle, pprime)
        _write_float_lines(handle, psirz.ravel(order="C"))
        _write_float_lines(handle, qpsi)
        handle.write(f"{nbbbs:5d}{limitr:5d}\n")

        boundary_pairs = np.column_stack((rbbbs, zbbbs)).ravel(order="C")
        _write_float_lines(handle, boundary_pairs)

        limiter_pairs = np.column_stack((rlim, zlim)).ravel(order="C")
        _write_float_lines(handle, limiter_pairs)

    return output_path
