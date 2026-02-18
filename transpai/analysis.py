#!/usr/bin/env python3
"""
Analysis utilities for TRANSP shots and batch comparisons.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Try to import toksearch and MDSplus
try:
    from toksearch.signal.mds import MdsTreePath, MdsSignal
    print("✓ toksearch MDS classes imported")
except ImportError as e:
    print(f"ERROR: toksearch not properly installed: {e}")
    print("Make sure to:")
    print("  1. Load modules: module load anaconda3/2024.10-1-gcc-13.2.0-e5yec mdsplus/7.142.81")
    print("  2. Activate a conda/env with toksearch + MDSplus")
    print("     Example: source activate <your_env_name>")
    sys.exit(1)

try:
    import MDSplus
    print("✓ MDSplus imported")
except ImportError as e:
    print(f"ERROR: MDSplus not available: {e}")
    print("Load MDSplus module: module load mdsplus/7.142.81")
    sys.exit(1)


def explore_tree_structure(tree_name: str, shot: int, server: str | None = None) -> dict:
    """
    Explore the structure of a TRANSP tree to find available nodes.
    """
    if server:
        os.environ["MDS_SERVER"] = server

    try:
        tree = MDSplus.Tree(tree_name, shot)
        print(f"\n{'='*80}")
        print(f"Exploring tree structure for {tree_name}, shot {shot}")
        print(f"{'='*80}\n")

        # Common TRANSP node paths to check
        common_paths = {
            # Input parameters
            ".INPUTS:IP": "Plasma current",
            ".INPUTS:BT": "Toroidal field",
            ".INPUTS:NER": "Electron density",
            ".INPUTS:TER": "Electron temperature",
            ".INPUTS:Q95": "Safety factor at 95% flux",
            ".INPUTS:Q0": "Safety factor on axis",
            ".INPUTS:BETAN": "Normalized beta",
            ".INPUTS:BETAP": "Poloidal beta",
            ".INPUTS:LI": "Internal inductance",
            ".INPUTS:ELONG": "Elongation",
            ".INPUTS:TRIA": "Triangularity",
            ".INPUTS:RMAG": "Magnetic axis R",
            ".INPUTS:ZMAG": "Magnetic axis Z",
            ".INPUTS:AMIN": "Minor radius",
            ".INPUTS:RMIN": "Inner radius",
            ".INPUTS:RMAJ": "Major radius",
            ".INPUTS:VOLUME": "Plasma volume",
            ".INPUTS:AREA": "Plasma area",
            # Time-dependent data
            ".RESULTS:IP": "Plasma current (time-dependent)",
            ".RESULTS:BT": "Toroidal field (time-dependent)",
            ".RESULTS:Q95": "Q95 (time-dependent)",
            ".RESULTS:BETAN": "Normalized beta (time-dependent)",
            ".RESULTS:NER": "Electron density (time-dependent)",
            ".RESULTS:TER": "Electron temperature (time-dependent)",
            # Equilibrium data
            ".RESULTS:EQ": "Equilibrium data",
            ".RESULTS:PSI": "Poloidal flux",
            ".RESULTS:PSIN": "Normalized poloidal flux",
            # Heating and current drive
            ".INPUTS:PINJ": "Injected power",
            ".INPUTS:PNBI": "Neutral beam power",
            ".INPUTS:PRF": "RF power",
            # Profiles
            ".RESULTS:PROFILES:NE": "Electron density profile",
            ".RESULTS:PROFILES:TE": "Electron temperature profile",
            ".RESULTS:PROFILES:TI": "Ion temperature profile",
            ".RESULTS:PROFILES:PSI": "Poloidal flux profile",
        }

        available_nodes: dict[str, dict] = {}
        missing_nodes = []

        for path, description in common_paths.items():
            try:
                node = tree.getNode(path)
                data = node.getData()
                available_nodes[path] = {
                    "description": description,
                    "data_shape": np.array(data).shape if hasattr(data, "shape") else "scalar",
                    "data_type": type(data).__name__,
                    "has_data": True,
                }
                print(f"✓ {path:40s} - {description}")
            except Exception:
                missing_nodes.append((path, description))

        if missing_nodes:
            print(f"\n{'='*80}")
            print("Nodes not found (may use different paths):")
            for path, desc in missing_nodes[:10]:
                print(f"  ✗ {path:40s} - {desc}")
            if len(missing_nodes) > 10:
                print(f"  ... and {len(missing_nodes) - 10} more")

        tree.close()
        return available_nodes

    except Exception as e:
        print(f"Error exploring tree: {e}")
        import traceback
        traceback.print_exc()
        return {}


def extract_transp_parameters(
    tree_name: str,
    shot: int,
    server: str | None = None,
    time_index: int | float | None = None,
) -> dict:
    """Extract key parameters from a TRANSP shot for parametric space definition."""
    if server:
        os.environ["MDS_SERVER"] = server

    parameters: dict[str, object] = {
        "shot": shot,
        "tree": tree_name,
        "server": server,
    }

    try:
        tree = MDSplus.Tree(tree_name, shot)
        print(f"\n{'='*80}")
        print(f"Extracting parameters from {tree_name}, shot {shot}")
        print(f"{'='*80}\n")

        def get_node_data(path, default=None, operation="mean"):
            try:
                node = tree.getNode(path)
                data = node.getData()

                if hasattr(data, "shape") and len(data.shape) > 0:
                    if time_index is not None:
                        if isinstance(time_index, int):
                            idx = min(time_index, len(data) - 1)
                            value = data[idx]
                        else:
                            time_node = node.getTime()
                            if time_node is not None:
                                time_array = np.array(time_node)
                                idx = np.argmin(np.abs(time_array - time_index))
                                value = data[idx]
                            else:
                                value = getattr(np, operation)(data)
                    else:
                        value = getattr(np, operation)(data)
                else:
                    value = float(data) if np.isscalar(data) else data

                return value
            except Exception:
                return default

        param_map = {
            "Ip": [".INPUTS:IP", ".RESULTS:IP"],
            "Bt": [".INPUTS:BT", ".RESULTS:BT"],
            "q95": [".INPUTS:Q95", ".RESULTS:Q95"],
            "q0": [".INPUTS:Q0"],
            "beta_n": [".INPUTS:BETAN", ".RESULTS:BETAN"],
            "beta_p": [".INPUTS:BETAP"],
            "li": [".INPUTS:LI"],
            "kappa": [".INPUTS:ELONG"],
            "delta": [".INPUTS:TRIA"],
            "R0": [".INPUTS:RMAG", ".INPUTS:RMAJ"],
            "a": [".INPUTS:AMIN"],
            "R_inner": [".INPUTS:RMIN"],
            "R_mag": [".INPUTS:RMAG"],
            "Z_mag": [".INPUTS:ZMAG"],
            "volume": [".INPUTS:VOLUME"],
            "area": [".INPUTS:AREA"],
            "ne_avg": [".INPUTS:NER", ".RESULTS:NER"],
            "Te_avg": [".INPUTS:TER", ".RESULTS:TER"],
            "P_inj": [".INPUTS:PINJ"],
            "P_NBI": [".INPUTS:PNBI"],
            "P_RF": [".INPUTS:PRF"],
        }

        for param_name, paths in param_map.items():
            value = None
            for path in paths:
                value = get_node_data(path)
                if value is not None:
                    break

            if value is not None:
                parameters[param_name] = float(value)
                print(f"  {param_name:15s} = {value:12.6g}")
            else:
                parameters[param_name] = None
                print(f"  {param_name:15s} = {'N/A':>12s}")

        if parameters.get("Ip") and parameters.get("a"):
            if parameters["a"] > 0:
                parameters["J_avg"] = parameters["Ip"] / (np.pi * parameters["a"] ** 2)
                print(f"  {'J_avg':15s} = {parameters['J_avg']:12.6g} MA/m^2")

        if parameters.get("beta_n") and parameters.get("Ip") and parameters.get("a") and parameters.get("Bt"):
            if parameters["a"] > 0 and parameters["Bt"] > 0:
                mu0 = 4e-7 * np.pi
                Bp = mu0 * parameters["Ip"] / (2 * np.pi * parameters["a"])
                parameters["Bp"] = Bp
                print(f"  {'Bp':15s} = {Bp:12.6g} T")

        if parameters.get("R0") and parameters.get("a"):
            if parameters["a"] > 0:
                parameters["A"] = parameters["R0"] / parameters["a"]
                print(f"  {'A':15s} = {parameters['A']:12.6g}")

        tree.close()
        return parameters

    except Exception as e:
        print(f"Error extracting parameters: {e}")
        import traceback
        traceback.print_exc()
        return parameters


def extract_time_series(
    tree_name: str,
    shot: int,
    server: str | None = None,
    paths: list[str] | None = None,
) -> pd.DataFrame:
    """Extract time-dependent data from TRANSP shot."""
    if server:
        os.environ["MDS_SERVER"] = server

    if paths is None:
        paths = [
            ".RESULTS:IP",
            ".RESULTS:BT",
            ".RESULTS:Q95",
            ".RESULTS:BETAN",
            ".RESULTS:NER",
            ".RESULTS:TER",
        ]

    try:
        tree = MDSplus.Tree(tree_name, shot)
        print(f"\n{'='*80}")
        print(f"Extracting time series from {tree_name}, shot {shot}")
        print(f"{'='*80}\n")

        data_dict: dict[str, np.ndarray] = {}

        for path in paths:
            try:
                node = tree.getNode(path)
                data = np.array(node.getData())
                time = np.array(node.getTime())

                col_name = path.split(":")[-1].lower()
                data_dict[col_name] = data

                if len(data_dict) == 1:
                    data_dict["time"] = time

                print(f"✓ {path:40s} - shape: {data.shape}")
            except Exception as e:
                print(f"✗ {path:40s} - Error: {e}")
                continue

        tree.close()

        if data_dict:
            return pd.DataFrame(data_dict)
        return pd.DataFrame()

    except Exception as e:
        print(f"Error extracting time series: {e}")
        import traceback
        traceback.print_exc()
        return pd.DataFrame()


def visualize_transp_data(parameters: dict, time_series: pd.DataFrame, shot: int, output_dir: Path | None = None):
    """Create comprehensive visualizations of TRANSP data for comparison with paper."""
    if output_dir is None:
        output_dir = Path("transp_analysis")
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)

    ax1 = fig.add_subplot(gs[0, 0])
    if not time_series.empty and "ip" in time_series.columns:
        ax1.plot(time_series["time"], time_series["ip"], "b-", linewidth=2, label="Ip [MA]")
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel("Plasma Current [MA]", color="b")
        ax1.tick_params(axis="y", labelcolor="b")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left")

    ax1_twin = ax1.twinx()
    if not time_series.empty and "bt" in time_series.columns:
        ax1_twin.plot(time_series["time"], time_series["bt"], "r-", linewidth=2, label="Bt [T]")
        ax1_twin.set_ylabel("Toroidal Field [T]", color="r")
        ax1_twin.tick_params(axis="y", labelcolor="r")
        ax1_twin.legend(loc="upper right")

    ax1.set_title(f"Shot {shot}: Plasma Current and Toroidal Field", fontsize=10, fontweight="bold")

    ax2 = fig.add_subplot(gs[0, 1])
    if not time_series.empty and "q95" in time_series.columns:
        ax2.plot(time_series["time"], time_series["q95"], "g-", linewidth=2, label="q95")
        ax2.set_xlabel("Time [s]")
        ax2.set_ylabel("q95", color="g")
        ax2.tick_params(axis="y", labelcolor="g")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper left")

    ax2_twin = ax2.twinx()
    if not time_series.empty and "betan" in time_series.columns:
        ax2_twin.plot(time_series["time"], time_series["betan"], "m-", linewidth=2, label="βN")
        ax2_twin.set_ylabel("Normalized Beta", color="m")
        ax2_twin.tick_params(axis="y", labelcolor="m")
        ax2_twin.legend(loc="upper right")

    ax2.set_title(f"Shot {shot}: Safety Factor and Beta", fontsize=10, fontweight="bold")

    ax3 = fig.add_subplot(gs[0, 2])
    if not time_series.empty and "ner" in time_series.columns:
        ax3.plot(time_series["time"], time_series["ner"], "c-", linewidth=2, label="ne [10¹⁹ m⁻³]")
        ax3.set_xlabel("Time [s]")
        ax3.set_ylabel("Electron Density [10¹⁹ m⁻³]", color="c")
        ax3.tick_params(axis="y", labelcolor="c")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="upper left")

    ax3_twin = ax3.twinx()
    if not time_series.empty and "ter" in time_series.columns:
        ax3_twin.plot(time_series["time"], time_series["ter"], "orange", linewidth=2, label="Te [keV]")
        ax3_twin.set_ylabel("Electron Temperature [keV]", color="orange")
        ax3_twin.tick_params(axis="y", labelcolor="orange")
        ax3_twin.legend(loc="upper right")

    ax3.set_title(f"Shot {shot}: Density and Temperature", fontsize=10, fontweight="bold")

    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis("off")

    param_data = []
    param_labels = []
    key_params = [
        ("Ip", "Plasma Current", "MA"),
        ("Bt", "Toroidal Field", "T"),
        ("q95", "Safety Factor q95", ""),
        ("q0", "Safety Factor q0", ""),
        ("beta_n", "Normalized Beta", ""),
        ("beta_p", "Poloidal Beta", ""),
        ("kappa", "Elongation", ""),
        ("delta", "Triangularity", ""),
        ("R0", "Major Radius", "m"),
        ("a", "Minor Radius", "m"),
        ("A", "Aspect Ratio", ""),
        ("ne_avg", "Avg Electron Density", "10¹⁹ m⁻³"),
        ("Te_avg", "Avg Electron Temp", "keV"),
        ("li", "Internal Inductance", ""),
    ]

    for key, label, unit in key_params:
        value = parameters.get(key)
        if value is not None:
            param_data.append(f"{value:.4g} {unit}" if unit else f"{value:.4g}")
            param_labels.append(label)

    if param_data:
        table_data = [[label, value] for label, value in zip(param_labels, param_data)]
        table = ax4.table(
            cellText=table_data,
            colLabels=["Parameter", "Value"],
            cellLoc="left",
            loc="center",
            colWidths=[0.4, 0.6],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 2)
        ax4.set_title(
            f"Shot {shot}: Extracted Parameters Summary",
            fontsize=12,
            fontweight="bold",
            pad=20,
        )

    ax5 = fig.add_subplot(gs[2, 0])
    if not time_series.empty and "q95" in time_series.columns and "betan" in time_series.columns:
        ax5.scatter(
            time_series["q95"],
            time_series["betan"],
            c=time_series["time"],
            cmap="viridis",
            s=20,
            alpha=0.6,
        )
        ax5.set_xlabel("q95")
        ax5.set_ylabel("Normalized Beta (βN)")
        ax5.grid(True, alpha=0.3)
        ax5.set_title("βN vs q95 Trajectory", fontsize=10, fontweight="bold")
        cbar = plt.colorbar(ax5.collections[0], ax=ax5)
        cbar.set_label("Time [s]")

    ax6 = fig.add_subplot(gs[2, 1])
    if not time_series.empty and "ip" in time_series.columns and "betan" in time_series.columns:
        ax6.scatter(
            time_series["ip"],
            time_series["betan"],
            c=time_series["time"],
            cmap="plasma",
            s=20,
            alpha=0.6,
        )
        ax6.set_xlabel("Plasma Current [MA]")
        ax6.set_ylabel("Normalized Beta (βN)")
        ax6.grid(True, alpha=0.3)
        ax6.set_title("βN vs Ip Trajectory", fontsize=10, fontweight="bold")
        cbar = plt.colorbar(ax6.collections[0], ax=ax6)
        cbar.set_label("Time [s]")

    ax7 = fig.add_subplot(gs[2, 2])
    if not time_series.empty and "ner" in time_series.columns and "ter" in time_series.columns:
        ax7.scatter(
            time_series["ner"],
            time_series["ter"],
            c=time_series["time"],
            cmap="coolwarm",
            s=20,
            alpha=0.6,
        )
        ax7.set_xlabel("Electron Density [10¹⁹ m⁻³]")
        ax7.set_ylabel("Electron Temperature [keV]")
        ax7.grid(True, alpha=0.3)
        ax7.set_title("Te vs ne Trajectory", fontsize=10, fontweight="bold")
        cbar = plt.colorbar(ax7.collections[0], ax=ax7)
        cbar.set_label("Time [s]")

    plt.suptitle(
        f"TRANSP Shot {shot} Analysis - Comparison with Paper Data",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )

    plot_file = output_dir / f"transp_shot_{shot}_analysis.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    print(f"\n✓ Visualization saved to {plot_file}")
    plt.close()


def save_parameters(parameters: dict, output_file: str | Path = "transp_parameters.json") -> None:
    """Save extracted parameters to JSON file."""
    params_clean = {}
    for key, value in parameters.items():
        if value is None:
            params_clean[key] = None
        elif isinstance(value, (np.integer, np.floating)):
            params_clean[key] = float(value)
        elif isinstance(value, np.ndarray):
            params_clean[key] = value.tolist()
        else:
            params_clean[key] = value

    with open(output_file, "w") as f:
        json.dump(params_clean, f, indent=2)

    print(f"\n✓ Parameters saved to {output_file}")


def analyze_parametric_space(parameters_list: list[dict]) -> dict:
    """Analyze multiple TRANSP shots to define parametric space."""
    if not parameters_list:
        return {}

    df = pd.DataFrame(parameters_list)
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    summary = {}
    for col in numeric_cols:
        if col not in ["shot"]:
            summary[col] = {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "median": float(df[col].median()),
            }

    return summary


def batch_process_shots(
    shots: list[int],
    tree_name: str = "TRANSP_NSTX",
    server: str = "TRANSPGRID.PPPL.GOV",
    output_dir: str | Path = "transp_analysis",
) -> tuple[list[dict], dict]:
    """Process multiple TRANSP shots and create comparison visualizations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    all_parameters = []
    all_time_series: dict[int, pd.DataFrame] = {}

    print("=" * 80)
    print(f"Batch Processing {len(shots)} TRANSP Shots")
    print("=" * 80)

    for i, shot in enumerate(shots, 1):
        print(f"\n{'='*80}")
        print(f"Processing shot {shot} ({i}/{len(shots)})")
        print(f"{'='*80}")

        try:
            parameters = extract_transp_parameters(tree_name, shot, server)
            all_parameters.append(parameters)

            time_series = extract_time_series(tree_name, shot, server)
            if not time_series.empty:
                all_time_series[shot] = time_series

            visualize_transp_data(parameters, time_series, shot, output_dir)
            print(f"✓ Shot {shot} processed successfully")

        except Exception as e:
            print(f"✗ Error processing shot {shot}: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n{'='*80}")
    print("Creating comparison visualizations")
    print(f"{'='*80}")

    create_comparison_plots(all_parameters, all_time_series, output_dir)

    print(f"\n{'='*80}")
    print("Parametric Space Analysis")
    print(f"{'='*80}")

    summary = analyze_parametric_space(all_parameters)

    summary_file = output_dir / "parametric_space_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"✓ Parametric space summary saved to {summary_file}")

    print("\nParametric Space Ranges:")
    print("-" * 80)
    print(f"{'Parameter':<20} {'Min':<15} {'Max':<15} {'Mean':<15} {'Std':<15}")
    print("-" * 80)

    for param, stats in summary.items():
        print(
            f"{param:<20} {stats['min']:<15.4g} {stats['max']:<15.4g} "
            f"{stats['mean']:<15.4g} {stats['std']:<15.4g}"
        )

    df_params = pd.DataFrame(all_parameters)
    csv_file = output_dir / "all_shots_parameters.csv"
    df_params.to_csv(csv_file, index=False)
    print(f"\n✓ All parameters saved to {csv_file}")

    return all_parameters, summary


def create_comparison_plots(
    all_parameters: list[dict],
    all_time_series: dict[int, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    """Create comparison plots across multiple shots."""
    output_dir = Path(output_dir)
    df_params = pd.DataFrame(all_parameters)

    if df_params.empty:
        print("No parameters to plot")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("Multi-Shot Comparison - TRANSP Parameters", fontsize=16, fontweight="bold")

    ax = axes[0, 0]
    if "Ip" in df_params.columns and "Bt" in df_params.columns:
        valid = df_params[["Ip", "Bt"]].dropna()
        if not valid.empty:
            ax.scatter(valid["Ip"], valid["Bt"], s=100, alpha=0.7, c=df_params["shot"][valid.index], cmap="viridis")
            ax.set_xlabel("Plasma Current [MA]")
            ax.set_ylabel("Toroidal Field [T]")
            ax.grid(True, alpha=0.3)
            ax.set_title("Ip vs Bt")
            cbar = plt.colorbar(ax.collections[0], ax=ax)
            cbar.set_label("Shot Number")

    ax = axes[0, 1]
    if "q95" in df_params.columns and "beta_n" in df_params.columns:
        valid = df_params[["q95", "beta_n"]].dropna()
        if not valid.empty:
            ax.scatter(valid["q95"], valid["beta_n"], s=100, alpha=0.7, c=df_params["shot"][valid.index], cmap="plasma")
            ax.set_xlabel("q95")
            ax.set_ylabel("Normalized Beta (βN)")
            ax.grid(True, alpha=0.3)
            ax.set_title("q95 vs βN")
            cbar = plt.colorbar(ax.collections[0], ax=ax)
            cbar.set_label("Shot Number")

    ax = axes[0, 2]
    if "kappa" in df_params.columns and "delta" in df_params.columns:
        valid = df_params[["kappa", "delta"]].dropna()
        if not valid.empty:
            ax.scatter(valid["kappa"], valid["delta"], s=100, alpha=0.7, c=df_params["shot"][valid.index], cmap="coolwarm")
            ax.set_xlabel("Elongation (κ)")
            ax.set_ylabel("Triangularity (δ)")
            ax.grid(True, alpha=0.3)
            ax.set_title("κ vs δ")
            cbar = plt.colorbar(ax.collections[0], ax=ax)
            cbar.set_label("Shot Number")

    ax = axes[1, 0]
    if "R0" in df_params.columns and "a" in df_params.columns:
        valid = df_params[["R0", "a"]].dropna()
        if not valid.empty:
            ax.scatter(valid["R0"], valid["a"], s=100, alpha=0.7, c=df_params["shot"][valid.index], cmap="viridis")
            ax.set_xlabel("Major Radius R0 [m]")
            ax.set_ylabel("Minor Radius a [m]")
            ax.grid(True, alpha=0.3)
            ax.set_title("R0 vs a")
            cbar = plt.colorbar(ax.collections[0], ax=ax)
            cbar.set_label("Shot Number")

    ax = axes[1, 1]
    if "ne_avg" in df_params.columns and "Te_avg" in df_params.columns:
        valid = df_params[["ne_avg", "Te_avg"]].dropna()
        if not valid.empty:
            ax.scatter(valid["ne_avg"], valid["Te_avg"], s=100, alpha=0.7, c=df_params["shot"][valid.index], cmap="plasma")
            ax.set_xlabel("Avg Electron Density [10¹⁹ m⁻³]")
            ax.set_ylabel("Avg Electron Temp [keV]")
            ax.grid(True, alpha=0.3)
            ax.set_title("ne vs Te")
            cbar = plt.colorbar(ax.collections[0], ax=ax)
            cbar.set_label("Shot Number")

    ax = axes[1, 2]
    key_params = ["Ip", "Bt", "q95", "beta_n", "kappa", "delta"]
    available_params = [p for p in key_params if p in df_params.columns]
    if available_params:
        data_to_plot = [df_params[p].dropna().values for p in available_params]
        bp = ax.boxplot(data_to_plot, labels=available_params, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.7)
        ax.set_ylabel("Parameter Value")
        ax.set_title("Parameter Ranges Across Shots")
        ax.grid(True, alpha=0.3, axis="y")
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout()
    comparison_file = output_dir / "multi_shot_comparison.png"
    plt.savefig(comparison_file, dpi=150, bbox_inches="tight")
    print(f"✓ Comparison plot saved to {comparison_file}")
    plt.close()

    if all_time_series:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle("Time Series Comparison Across Shots", fontsize=16, fontweight="bold")

        ax = axes[0, 0]
        for shot, ts in all_time_series.items():
            if "ip" in ts.columns and "time" in ts.columns:
                ax.plot(ts["time"], ts["ip"], label=f"Shot {shot}", alpha=0.7, linewidth=2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Plasma Current [MA]")
        ax.set_title("Ip Time Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        for shot, ts in all_time_series.items():
            if "q95" in ts.columns and "time" in ts.columns:
                ax.plot(ts["time"], ts["q95"], label=f"Shot {shot}", alpha=0.7, linewidth=2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("q95")
        ax.set_title("q95 Time Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        for shot, ts in all_time_series.items():
            if "betan" in ts.columns and "time" in ts.columns:
                ax.plot(ts["time"], ts["betan"], label=f"Shot {shot}", alpha=0.7, linewidth=2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Normalized Beta (βN)")
        ax.set_title("βN Time Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        for shot, ts in all_time_series.items():
            if "ner" in ts.columns and "time" in ts.columns:
                ax.plot(ts["time"], ts["ner"], label=f"Shot {shot}", alpha=0.7, linewidth=2)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Electron Density [10¹⁹ m⁻³]")
        ax.set_title("ne Time Evolution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        timeseries_file = output_dir / "multi_shot_timeseries.png"
        plt.savefig(timeseries_file, dpi=150, bbox_inches="tight")
        print(f"✓ Time series comparison saved to {timeseries_file}")
        plt.close()


def main_single() -> None:
    """Entry point for single-shot analysis."""
    print("=" * 80)
    print("TRANSP Shot Analysis for Parametric Space Definition")
    print("=" * 80)
    print("\nThis script extracts key parameters from TRANSP simulations")
    print("to define a parametric space for generating NSTX-U equilibria.\n")

    tree_name = "TRANSP_NSTX"
    server = "TRANSPGRID.PPPL.GOV"

    if len(sys.argv) > 1:
        try:
            shot = int(sys.argv[1])
        except ValueError:
            print(f"Error: Invalid shot number '{sys.argv[1]}'. Using default.")
            shot = 139047
    else:
        shot = 139047

    print(f"Tree: {tree_name}")
    print(f"Server: {server}")
    print(f"Shot: {shot}\n")

    print("\n" + "=" * 80)
    print("Step 1: Exploring tree structure")
    print("=" * 80)
    explore_tree_structure(tree_name, shot, server)

    print("\n" + "=" * 80)
    print("Step 2: Extracting key parameters")
    print("=" * 80)
    parameters = extract_transp_parameters(tree_name, shot, server)

    print("\n" + "=" * 80)
    print("Step 3: Extracting time series data")
    print("=" * 80)
    time_series = extract_time_series(tree_name, shot, server)

    if not time_series.empty:
        print(f"\nTime series shape: {time_series.shape}")
        print(f"Time range: {time_series['time'].min():.3f} - {time_series['time'].max():.3f} s")
        print("\nFirst few rows:")
        print(time_series.head())

    print("\n" + "=" * 80)
    print("Step 4: Creating visualizations")
    print("=" * 80)
    output_dir = Path("transp_analysis")
    output_dir.mkdir(exist_ok=True)
    visualize_transp_data(parameters, time_series, shot, output_dir)

    print("\n" + "=" * 80)
    print("Step 5: Saving results")
    print("=" * 80)
    save_parameters(parameters, output_dir / f"transp_shot_{shot}_parameters.json")

    if not time_series.empty:
        csv_file = output_dir / f"transp_shot_{shot}_timeseries.csv"
        time_series.to_csv(csv_file, index=False)
        print(f"✓ Time series saved to {csv_file}")

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print("\nExtracted parameters for parametric space definition:")
    print(f"  Shot: {shot}")
    for key, value in parameters.items():
        if key not in ["shot", "tree", "server"] and value is not None:
            print(f"  {key:15s} = {value:12.6g}")

    print("\n" + "=" * 80)
    print("Next steps:")
    print("=" * 80)
    print(f"1. Review the visualization in transp_analysis/transp_shot_{shot}_analysis.png")
    print("2. Compare with paper figures/tables")
    print("3. Repeat this process for multiple shots from Table 2")
    print("4. Use analyze_parametric_space() to compute ranges")
    print("5. Define parametric space bounds based on the analysis")
    print("6. Use these bounds to generate NSTX-U equilibria")
    print("=" * 80)


def main_batch() -> None:
    """Entry point for batch processing."""
    if len(sys.argv) > 1:
        shots = [int(s) for s in sys.argv[1:]]
    else:
        print("No shots provided. Using example shots.")
        print("Usage: python scripts/batch_analyze_transp.py <shot1> <shot2> <shot3> ...")
        print("Example: python scripts/batch_analyze_transp.py 139047 139048 139049")
        shots = [139047]

    tree_name = "TRANSP_NSTX"
    server = "TRANSPGRID.PPPL.GOV"
    batch_process_shots(shots, tree_name, server)
