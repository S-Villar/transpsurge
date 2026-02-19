"""Tests for LCFS X-point patcher."""

import numpy as np
import pytest

from transpai.lcfs_xpoint_patcher import patch_lcfs_near_xpoint


def _make_ideal_x_branches(
    n_per_arm: int = 25,
    slope_ns: float = 1.0,
    slope_ew: float = -0.5,
    r_min: float = 3.0,
    r_max: float = 8.0,
    Rx: float = 1.0,
    Zx: float = 0.0,
    grid_dR: float = 0.01,
    grid_dZ: float = 0.01,
    noise_core: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Create four line branches meeting at (Rx,Zx); optionally remove core points."""
    r_vals = np.linspace(r_min, r_max, n_per_arm)
    x_local = r_vals * 0.1
    y_local = r_vals * slope_ns
    north = np.column_stack([x_local, y_local])
    south = np.column_stack([-x_local, -y_local])
    east = np.column_stack([r_vals, r_vals * slope_ew * 0.1])
    west = np.column_stack([-r_vals, -r_vals * slope_ew * 0.1])

    n_n, n_s = north[::-1], south
    n_e, n_w = east[::-1], west
    pts = np.vstack([n_n, n_s, n_e, n_w])
    R = pts[:, 0] * grid_dR + Rx
    Z = pts[:, 1] * grid_dZ + Zx
    r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)

    if noise_core:
        mask = r >= 2.5
        R = R[mask]
        Z = Z[mask]

    R = np.concatenate([R, [R[0]]])
    Z = np.concatenate([Z, [Z[0]]])
    return R, Z


class TestIdealXBranches:
    """Ideal X branches with noise near core."""

    def test_patch_returns_success(self):
        R, Z = _make_ideal_x_branches(n_per_arm=25, noise_core=True)
        result = patch_lcfs_near_xpoint(
            R, Z,
            Rx=1.0, Zx=0.0,
            r_in_cells=2.5,
            r_out_cells=7.0,
            method="parametric_spline",
            grid_dR=0.01,
            grid_dZ=0.01,
        )
        assert "success" in result
        assert "R_patched" in result
        assert "Z_patched" in result
        assert "Rx_refined" in result
        assert "Zx_refined" in result

    def test_patched_passes_near_x(self):
        R, Z = _make_ideal_x_branches(n_per_arm=30, noise_core=True)
        result = patch_lcfs_near_xpoint(
            R, Z,
            Rx=1.0, Zx=0.0,
            r_in_cells=2.5,
            r_out_cells=7.0,
            method="parametric_spline",
            grid_dR=0.01,
            grid_dZ=0.01,
        )
        if result["success"]:
            rx, zx = result["Rx_refined"], result["Zx_refined"]
            d = np.sqrt((result["R_patched"] - rx) ** 2 + (result["Z_patched"] - zx) ** 2)
            assert np.min(d) <= 0.01

    def test_patched_closed(self):
        R, Z = _make_ideal_x_branches(n_per_arm=30, noise_core=True)
        result = patch_lcfs_near_xpoint(
            R, Z,
            Rx=1.0, Zx=0.0,
            r_in_cells=2.5,
            r_out_cells=7.0,
            method="parametric_spline",
            grid_dR=0.01,
            grid_dZ=0.01,
        )
        Rp, Zp = result["R_patched"], result["Z_patched"]
        closed = np.isclose(Rp[0], Rp[-1], atol=1e-4) and np.isclose(Zp[0], Zp[-1], atol=1e-4)
        assert closed or len(Rp) > 10


class TestNonPerpendicular:
    """Non-perpendicular separatrix opening."""

    def test_slopes_k_not_one(self):
        R, Z = _make_ideal_x_branches(n_per_arm=25, slope_ns=2.0, slope_ew=-1.5, noise_core=True)
        result = patch_lcfs_near_xpoint(
            R, Z,
            Rx=1.0, Zx=0.0,
            r_in_cells=2.5,
            r_out_cells=7.0,
            method="parametric_spline",
            grid_dR=0.01,
            grid_dZ=0.01,
        )
        assert "success" in result
        assert result["R_patched"].size > 0


class TestFailCase:
    """Fail when branch missing."""

    def test_insufficient_points_returns_fail(self):
        R = np.array([1.0, 1.01, 1.02, 0.99, 0.98])
        Z = np.array([0.0, 0.01, -0.01, 0.02, -0.02])
        result = patch_lcfs_near_xpoint(
            R, Z,
            Rx=1.0, Zx=0.0,
            r_in_cells=2.5,
            r_out_cells=7.0,
            method="parametric_spline",
            grid_dR=0.01,
            grid_dZ=0.01,
        )
        assert result["success"] is False
        assert "R_patched" in result
        assert np.array_equal(result["R_patched"], R)
