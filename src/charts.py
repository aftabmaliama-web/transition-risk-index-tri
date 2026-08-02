"""Static chart generation for TRI analytical outputs."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MPLCONFIGDIR = PROJECT_ROOT / ".matplotlib"
MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch


CHART_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#D5D9E2",
    "axes.labelcolor": "#2F3645",
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "font.size": 10,
    "axes.titleweight": "bold",
}

RISK_COLORS = {
    "Low transition risk": "#2E8B57",
    "Moderate transition risk": "#D99A22",
    "High transition risk": "#C44536",
}


def generate_all_charts(
    scored_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    output_dir: Path | str,
) -> list[Path]:
    """Generate the static PNG chart set required for the project."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(CHART_STYLE)

    paths = [
        plot_top_10_risk(scored_df, output_path / "tri_top_10_risk.png"),
        plot_risk_band_distribution(scored_df, output_path / "risk_band_distribution.png"),
        plot_risk_driver_frequency(scored_df, output_path / "risk_driver_frequency.png"),
        plot_scenario_comparison(scenario_df, output_path / "scenario_comparison.png"),
        plot_sensitivity_stability(sensitivity_df, output_path / "sensitivity_stability.png"),
        plot_model_pipeline(output_path / "model_pipeline.png"),
    ]
    return paths


def plot_top_10_risk(scored_df: pd.DataFrame, output_path: Path) -> Path:
    top = scored_df.nlargest(10, "tri_score").sort_values("tri_score")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["country"], top["tri_score"], color="#C44536")
    ax.set_title("Top 10 Transition Risk Scores")
    ax.set_xlabel("TRI score, 0-100")
    ax.set_xlim(0, 100)
    _label_barh(ax)
    _clean_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_risk_band_distribution(scored_df: pd.DataFrame, output_path: Path) -> Path:
    order = ["Low transition risk", "Moderate transition risk", "High transition risk"]
    counts = scored_df["risk_band"].value_counts().reindex(order, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(counts.index, counts.values, color=[RISK_COLORS[label] for label in counts.index])
    ax.set_title("Risk Band Distribution")
    ax.set_ylabel("Number of countries")
    ax.tick_params(axis="x", labelrotation=20)
    _label_bars(ax)
    _clean_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_risk_driver_frequency(scored_df: pd.DataFrame, output_path: Path) -> Path:
    counts = scored_df["top_risk_driver"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(counts.index, counts.values, color="#2F80A8")
    ax.set_title("Most Common Top Risk Drivers")
    ax.set_xlabel("Number of countries")
    _label_barh(ax, decimals=0)
    _clean_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_scenario_comparison(scenario_df: pd.DataFrame, output_path: Path) -> Path:
    order = ["Rapid withdrawal", "Gradual taper", "Targeted extension"]
    summary = (
        scenario_df.groupby("scenario")["scenario_tri_score"]
        .mean()
        .reindex(order)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        summary["scenario"],
        summary["scenario_tri_score"],
        color=["#C44536", "#D99A22", "#2E8B57"],
    )
    ax.set_title("Average TRI Score by Aid-Exit Scenario")
    ax.set_ylabel("Average scenario TRI score")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", labelrotation=15)
    _label_bars(ax)
    _clean_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sensitivity_stability(sensitivity_df: pd.DataFrame, output_path: Path) -> Path:
    least_stable = sensitivity_df.nsmallest(10, "classification_stability_pct").sort_values(
        "classification_stability_pct"
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [
        "#C44536" if value < 80 else "#D99A22" if value < 90 else "#2E8B57"
        for value in least_stable["classification_stability_pct"]
    ]
    ax.barh(least_stable["country"], least_stable["classification_stability_pct"], color=colors)
    ax.set_title("Classification Stability Under Weight Perturbation")
    ax.set_xlabel("Share of simulations retaining baseline risk band (%)")
    ax.set_xlim(0, 100)
    _label_barh(ax, decimals=1)
    _clean_axis(ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_model_pipeline(output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.axis("off")
    steps = [
        "Raw indicators",
        "Cleaned dataset",
        "Normalized risk features",
        "TRI scoring",
        "Sensitivity testing",
        "Scenario simulation",
        "Excel dashboard",
    ]
    x_positions = [0.02, 0.17, 0.34, 0.51, 0.66, 0.81, 0.94]
    y = 0.52
    for idx, (step, x) in enumerate(zip(steps, x_positions)):
        box_width = 0.12 if idx not in {2, 5, 6} else 0.145
        patch = FancyBboxPatch(
            (x - box_width / 2, y - 0.16),
            box_width,
            0.32,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            linewidth=1,
            edgecolor="#B8C1CC",
            facecolor="#F5F7FA",
        )
        ax.add_patch(patch)
        ax.text(x, y, step, ha="center", va="center", fontsize=9, color="#2F3645", wrap=True)
        if idx < len(steps) - 1:
            next_x = x_positions[idx + 1]
            ax.annotate(
                "",
                xy=(next_x - 0.08, y),
                xytext=(x + 0.08, y),
                arrowprops={"arrowstyle": "->", "color": "#5B6472", "lw": 1.4},
            )
    ax.set_title("TRI Model Pipeline", loc="left", fontweight="bold", color="#2F3645")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _label_bars(ax: plt.Axes, decimals: int = 1) -> None:
    for container in ax.containers:
        labels = [
            f"{bar.get_height():.{decimals}f}" if decimals else f"{bar.get_height():.0f}"
            for bar in container
        ]
        ax.bar_label(container, labels=labels, padding=3, fontsize=9)


def _label_barh(ax: plt.Axes, decimals: int = 1) -> None:
    for container in ax.containers:
        labels = [
            f"{bar.get_width():.{decimals}f}" if decimals else f"{bar.get_width():.0f}"
            for bar in container
        ]
        ax.bar_label(container, labels=labels, padding=3, fontsize=9)


def _clean_axis(ax: plt.Axes) -> None:
    ax.grid(axis="x", linestyle="-", linewidth=0.5, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
