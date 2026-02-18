"""Utilities for summarizing Zarr equilibrium datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import zarr


def _collect_attr(root: zarr.Group, key: str) -> list[float]:
    values: list[float] = []
    for name, group in root.groups():
        val = group.attrs.get(key)
        if val is None:
            continue
        try:
            values.append(float(val))
        except (TypeError, ValueError):
            continue
    return values


def _paired_attrs(root: zarr.Group, xkey: str, ykey: str) -> tuple[np.ndarray, np.ndarray]:
    x_vals: list[float] = []
    y_vals: list[float] = []
    for name, group in root.groups():
        xval = group.attrs.get(xkey)
        yval = group.attrs.get(ykey)
        if xval is None or yval is None:
            continue
        try:
            x_vals.append(float(xval))
            y_vals.append(float(yval))
        except (TypeError, ValueError):
            continue
    return np.asarray(x_vals), np.asarray(y_vals)


def generate_zarr_stats_plots(zarr_path: str, output_dir: str) -> dict[str, Path]:
    """Generate scatterplots from a consolidated Zarr store."""
    root = zarr.open_group(zarr_path, mode="r")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plots: dict[str, Path] = {}

    def _scatter(x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, fname: str) -> None:
        fig, ax = plt.subplots(figsize=(6, 4))
        if x.size == 0 or y.size == 0:
            ax.text(0.5, 0.5, "No data available", ha="center", va="center")
        else:
            ax.scatter(x, y, s=18, alpha=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        fig.tight_layout()
        path = out_dir / fname
        fig.savefig(path, dpi=150)
        plt.close(fig)
        plots[fname] = path

    x, y = _paired_attrs(root, "R0", "a")
    _scatter(x, y, "R0 [m]", "a [m]", "zarr_stats_R0_vs_a.png")

    x, y = _paired_attrs(root, "a", "kappa")
    _scatter(x, y, "a [m]", "kappa", "zarr_stats_kappa_vs_a.png")

    x, y = _paired_attrs(root, "a", "delta")
    _scatter(x, y, "a [m]", "delta", "zarr_stats_delta_vs_a.png")

    x, y = _paired_attrs(root, "delta", "kappa")
    _scatter(x, y, "delta", "kappa", "zarr_stats_kappa_vs_delta.png")

    x, y = _paired_attrs(root, "a", "dRsep")
    _scatter(x, y, "a [m]", "dRsep [m]", "zarr_stats_dRsep_vs_a.png")

    x, y = _paired_attrs(root, "a", "q0")
    _scatter(x, y, "a [m]", "q0", "zarr_stats_q0_vs_a.png")

    x, y = _paired_attrs(root, "a", "q95")
    _scatter(x, y, "a [m]", "q95", "zarr_stats_q95_vs_a.png")

    x, y = _paired_attrs(root, "a", "p0")
    _scatter(x, y, "a [m]", "p0", "zarr_stats_p0_vs_a.png")

    x, y = _paired_attrs(root, "a", "temax")
    _scatter(x, y, "a [m]", "Te max [eV]", "zarr_stats_Temax_vs_a.png")

    x, y = _paired_attrs(root, "a", "nemax")
    _scatter(x, y, "a [m]", "ne max [m^-3]", "zarr_stats_nemax_vs_a.png")

    x, y = _paired_attrs(root, "a", "xpoint_count")
    _scatter(x, y, "a [m]", "xpoint_count", "zarr_stats_xpoints_vs_a.png")

    return plots


def generate_zarr_stats_multipanel(zarr_path: str, output_path: str) -> Path:
    """Generate a multipanel scatter figure of key scalar spreads."""
    root = zarr.open_group(zarr_path, mode="r")
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    panels = [
        ("R0", "a", "R0 [m]", "a [m]"),
        ("delta", "kappa", "delta", "kappa"),
        ("a", "q95", "a [m]", "q95"),
        ("a", "q0", "a [m]", "q0"),
        ("a", "p0", "a [m]", "p0"),
        ("a", "nemax", "a [m]", "ne max [m^-3]"),
        ("a", "temax", "a [m]", "Te max [eV]"),
        ("a", "dRsep", "a [m]", "dRsep [m]"),
        ("a", "xpoint_count", "a [m]", "xpoint_count"),
    ]
    for ax, (xkey, ykey, xlabel, ylabel) in zip(axes.flat, panels):
        x, y = _paired_attrs(root, xkey, ykey)
        if x.size == 0 or y.size == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
        else:
            ax.scatter(x, y, s=14, alpha=0.7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
