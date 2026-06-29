from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from .descriptors import CurveStats, phase_fractions
from .slicing import sample_to_2d

DEFAULT_COLORS = {
    "GT": "#E69F00",
    "WGAN-GP": "#0072B2",
    "DDPM": "#009E73",
    "FM": "#D50035",
    "Flow-Matching": "#CC79A7",
}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def color_for(name: str, colors: dict[str, str] | None = None) -> str | None:
    if colors and name in colors:
        return colors[name]
    return DEFAULT_COLORS.get(name)


def plot_histograms(data_by_name: dict[str, np.ndarray], out_path: Path, colors: dict[str, str] | None = None, bins: int = 64, title: str = "Intensity histogram"):
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, arr in data_by_name.items():
        ax.hist(np.asarray(arr).ravel(), bins=bins, density=True, alpha=0.35, label=name, color=color_for(name, colors))
    ax.set_xlabel("Intensity / value")
    ax.set_ylabel("PDF")
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_random_grid(samples: np.ndarray, out_path: Path, rows: int = 4, cols: int = 4, seed: int = 0, orientation: str = "xy", title: str | None = None, dpi: int = 300, cmap: str = "gray"):
    ensure_dir(out_path.parent)
    arr = np.asarray(samples)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.atleast_1d(axes).reshape(rows, cols)
    for ax in axes.flat:
        idx = int(rng.integers(0, arr.shape[0]))
        if arr[idx].ndim == 3:
            ori = rng.choice(["xy", "xz", "yz"]) if orientation == "random" else orientation
            img = sample_to_2d(arr[idx], ori, seed=int(rng.integers(0, 2**31 - 1)))
        else:
            img = arr[idx]
        ax.imshow(img, cmap=cmap, interpolation="nearest")
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_phase_fraction_boxplot(labels_by_name: dict[str, np.ndarray], out_path: Path, colors: dict[str, str] | None = None, num_phases: int | None = None, dpi: int = 300):
    ensure_dir(out_path.parent)
    names = list(labels_by_name)
    if num_phases is None:
        num_phases = max(int(np.max(lab)) + 1 for lab in labels_by_name.values())
    fig, axes = plt.subplots(1, num_phases, figsize=(max(3.0 * num_phases, 5), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for p, ax in enumerate(axes):
        data = []
        for name in names:
            fr = phase_fractions(labels_by_name[name], num_phases=num_phases)
            data.append(fr[:, p])
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True)
        for box, name in zip(bp["boxes"], names):
            c = color_for(name, colors)
            if c:
                box.set_facecolor(c)
            box.set_edgecolor("black")
        for median in bp["medians"]:
            median.set_color("black")
        ax.set_title(f"Phase {p}")
        ax.set_xticks(np.arange(1, len(names) + 1))
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.grid(True, axis="y", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if p == 0:
            ax.set_ylabel("Phase fraction")
        else:
            ax.tick_params(axis="y", labelleft=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_curves(curves: dict[str, CurveStats], out_path: Path, xlabel: str, ylabel: str, colors: dict[str, str] | None = None, title: str | None = None, xlim: tuple[float, float] | None = None, ylim: tuple[float, float] | None = None, dpi: int = 300):
    ensure_dir(out_path.parent)
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, c in curves.items():
        col = color_for(name, colors)
        lower = np.maximum(c.mean - c.std, 0.0)
        upper = c.mean + c.std
        ax.plot(c.x, c.mean, label=name, color=col, linewidth=2)
        ax.fill_between(c.x, lower, upper, color=col, alpha=0.25)
    if title:
        ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
