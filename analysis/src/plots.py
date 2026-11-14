"""Plot helpers with a consistent style."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .common import REPO_ROOT

PALETTE = ["#2E86AB", "#F18F01", "#C73E1D", "#6A994E", "#7B2CBF", "#6C757D"]
SPLIT_COLORS = {"train": "#2E86AB", "val": "#F18F01", "test": "#C73E1D"}


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "DejaVu Sans",
        }
    )


def save(fig: plt.Figure, cfg: dict, name: str, tight: bool = True) -> Path:
    if tight:
        fig.tight_layout()
    path = cfg["output_dir"] / "figures" / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"fig: {path.relative_to(REPO_ROOT)}")
    return path


def hist(
    values,
    cfg: dict,
    name: str,
    title: str,
    xlabel: str,
    bins: int = 60,
    log: bool = False,
    color: str | None = None,
    figsize=(7, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    ax.hist(vals, bins=bins, color=color or PALETTE[0], alpha=0.85)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    return save(fig, cfg, name)


def hist_overlay(
    series: dict[str, np.ndarray],
    cfg: dict,
    name: str,
    title: str,
    xlabel: str,
    bins: int = 60,
    density: bool = True,
    figsize=(8, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    for label, values in series.items():
        vals = np.asarray(values, dtype=float)
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=bins, density=density, alpha=0.45, label=label,
                color=SPLIT_COLORS.get(label, None))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density" if density else "count")
    ax.legend()
    return save(fig, cfg, name)


def bar(
    labels,
    values,
    cfg: dict,
    name: str,
    title: str,
    xlabel: str,
    ylabel: str,
    errors=None,
    color: str | None = None,
    horizontal: bool = False,
    figsize=(8, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    positions = np.arange(len(labels))
    if horizontal:
        ax.barh(positions, values, xerr=errors, color=color or PALETTE[0], alpha=0.88)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels)
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
        ax.invert_yaxis()
    else:
        ax.bar(positions, values, yerr=errors, color=color or PALETTE[0], alpha=0.88)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    ax.set_title(title)
    return save(fig, cfg, name)


def grouped_bar(
    categories,
    series: dict[str, list],
    cfg: dict,
    name: str,
    title: str,
    xlabel: str,
    ylabel: str,
    errors: dict[str, list] | None = None,
    figsize=(9, 4),
):
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(categories))
    width = 0.8 / max(len(series), 1)
    for i, (label, values) in enumerate(series.items()):
        err = errors.get(label) if errors else None
        ax.bar(x + i * width - 0.4 + width / 2, values, width=width,
               label=label, color=SPLIT_COLORS.get(label, PALETTE[i % len(PALETTE)]),
               yerr=err, alpha=0.88, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return save(fig, cfg, name)


def heatmap(matrix: np.ndarray, labels, cfg: dict, name: str, title: str,
            figsize=(12, 10), annot: bool = False, fmt: str = ".2f", vmin=-1, vmax=1,
            cmap: str = "RdBu_r"):
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(matrix, xticklabels=labels, yticklabels=labels, cmap=cmap,
                vmin=vmin, vmax=vmax, annot=annot, fmt=fmt, ax=ax,
                cbar_kws={"shrink": 0.7})
    ax.set_title(title)
    return save(fig, cfg, name)


def boxplot(df, x: str, y: str, cfg: dict, name: str, title: str,
            order=None, figsize=(10, 4), rotate: int = 20):
    fig, ax = plt.subplots(figsize=figsize)
    sns.boxplot(data=df, x=x, y=y, order=order, ax=ax, color=PALETTE[0])
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if rotate:
        ax.tick_params(axis="x", rotation=rotate)
    return save(fig, cfg, name)


def line(x, y, cfg: dict, name: str, title: str, xlabel: str, ylabel: str,
         label: str | None = None, figsize=(8, 4), rotate: int = 0):
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(x, y, marker="o", color=PALETTE[0], label=label)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if rotate:
        ax.tick_params(axis="x", rotation=rotate)
    if label:
        ax.legend()
    return save(fig, cfg, name)


def scatter(x, y, cfg: dict, name: str, title: str, xlabel: str, ylabel: str,
            alpha: float = 0.3, size: float = 8, figsize=(7, 5)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x, y, s=size, alpha=alpha, color=PALETTE[0])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return save(fig, cfg, name)
