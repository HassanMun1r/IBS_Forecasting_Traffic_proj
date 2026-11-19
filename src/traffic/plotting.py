"""Common chart style and the standard evaluation charts every member produces."""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated colour-blind-safe categorical order (blue, orange, aqua, yellow, magenta, green, violet, red) and recessive inks.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR, BASELINE_COLOR = BLUE, ORANGE


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "legend.frameon": False,
    })


def save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / f"{name}.png")
    plt.show()


def _colors(models, colors):
    return colors or {m: c for m, c in zip(models, [BASELINE_COLOR, MODEL_COLOR])}


def plot_mae_by_horizon(fc: pd.DataFrame, title: str, colors: dict | None = None):
    mae_h = fc.assign(ae=(fc.y - fc.f).abs()).groupby(["h", "model"])["ae"].mean().unstack()
    colors = _colors(list(mae_h.columns), colors)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for m in mae_h.columns:
        ax.plot(mae_h.index, mae_h[m], color=colors[m], marker="o", ms=4, label=m)
    for x in (7.5, 14.5):
        ax.axvline(x, color=INK2, lw=0.8, ls=":")
    ax.set_xlim(0.5, 28.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("Forecast horizon (days ahead)")
    ax.set_ylabel("MAE (collisions per day)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return fig


def plot_mae_per_origin(per_origin: pd.DataFrame, title: str, colors: dict | None = None):
    colors = _colors(list(per_origin.columns), colors)
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for m in per_origin.columns:
        ax.plot(per_origin.index, per_origin[m], color=colors[m], marker="o", ms=5, label=m)
    ax.set_ylim(0, None)
    ax.set_ylabel("MAE over the 28-day window")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def plot_example(fc: pd.DataFrame, y: pd.Series, origins, model: str, baseline: str, title: str):
    fig, axes = plt.subplots(1, len(origins), figsize=(12, 4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, o in zip(axes, origins):
        hist = y[o - pd.Timedelta(days=28): o - pd.Timedelta(days=1)]
        d = fc[fc.origin == o]
        dm, db = d[d.model == model].set_index("date"), d[d.model == baseline].set_index("date")
        ax.plot(hist.index, hist, color=INK2, lw=1.2, label="History")
        ax.fill_between(dm.index, dm.lo95, dm.hi95, color=MODEL_COLOR, alpha=0.12, lw=0, label=f"{model} 95% interval")
        ax.fill_between(dm.index, dm.lo80, dm.hi80, color=MODEL_COLOR, alpha=0.22, lw=0, label=f"{model} 80% interval")
        ax.plot(dm.index, dm.y, color=INK, lw=1.4, marker="o", ms=3, label="Actual")
        ax.plot(db.index, db.f, color=BASELINE_COLOR, lw=1.4, ls="--", label=baseline)
        ax.plot(dm.index, dm.f, color=MODEL_COLOR, lw=2, label=model)
        ax.axvline(o, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"Origin {o:%d %b %Y}")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Collisions per day")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    h_, l_ = axes[-1].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=6, fontsize=9)
    return fig


def plot_coverage(cov: pd.DataFrame, models: list[str], title: str, colors: dict | None = None):
    """``cov`` is indexed by horizon band with MultiIndex columns (metric, model)."""
    colors = _colors(models, colors)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    bands = list(cov.index)
    x = np.arange(len(bands))
    w = 0.8 / len(models)
    for ax, lvl in zip(axes, ["80", "95"]):
        for j, m in enumerate(models):
            ax.bar(x + (j - (len(models) - 1) / 2) * w, cov[(f"Coverage_{lvl}_%", m)], width=w - 0.02, color=colors[m], label=m)
        ax.axhline(int(lvl), color=INK, lw=1, ls="--")
        ax.text(len(bands) - 0.45, int(lvl) + 1.5, f"nominal {lvl}%", color=INK, fontsize=9, ha="right")
        ax.set_xticks(x, bands)
        ax.set_title(f"{lvl}% interval: empirical coverage")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Share of actuals inside the interval (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=len(models))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", y=1.02)
    return fig
