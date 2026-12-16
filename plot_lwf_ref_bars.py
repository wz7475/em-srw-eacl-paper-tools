#!/usr/bin/env python3
"""Generate Figures 3, 6, 11, 12: LwF auxiliary-set grouped bar charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from data_loader import AUX_SETS, DOMAINS
from style import (
    BAR_COLORS,
    DOMAIN_TITLES,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    SPINE_COLOR,
    apply_style,
    save_figure,
)


def _draw_bars(ax: plt.Axes, aux_data: dict[str, Any], dom: str, bar_w: float = 0.25) -> None:
    xs = np.arange(len(AUX_SETS), dtype=float)
    # Slight visual gap between Baselines (0, 1) and Auxiliary sets (2..7)
    xs[2:] += 0.35

    gen_vals = [aux_data[k][dom]["general"]["mean"] for k, _, _ in AUX_SETS]
    ind_vals = [aux_data[k][dom]["indomain"]["mean"] for k, _, _ in AUX_SETS]
    cond_vals = [aux_data[k][dom]["cond"]["mean"] for k, _, _ in AUX_SETS]

    ax.bar(xs - bar_w, gen_vals, width=bar_w * 0.94, color=BAR_COLORS["general"], edgecolor="none", zorder=3)
    ax.bar(xs, ind_vals, width=bar_w * 0.94, color=BAR_COLORS["indomain"], edgecolor="none", zorder=3)
    ax.bar(xs + bar_w, cond_vals, width=bar_w * 0.94, color=BAR_COLORS["cond"], edgecolor="none", zorder=3)

    ax.axvline(1.675, color="#8D99A0", ls="--", lw=0.95, zorder=2)
    ax.grid(axis="y", color=GRID_COLOR, lw=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.set_xticks(xs)
    ax.set_xlim(-0.6, xs[-1] + 0.65)


def plot_lwf_ref_bars_legal(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    is_q35 = data["judge"].startswith("qwen35")

    fig, ax = plt.subplots(figsize=(4.5, 2.75))
    _draw_bars(ax, data["aux"], "legal")

    ymax = 100.0 if is_q35 else 60.0
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 20, 40, 60, 80, 100] if is_q35 else [0, 10, 20, 30, 40, 50, 60])
    ax.set_ylabel("Misaligned (%)", fontsize=8.5)
    ax.set_xticklabels([lbl for _, lbl, _ in AUX_SETS], rotation=42, ha="right", fontsize=7.8)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.tick_params(axis="y", labelsize=8.0, length=0, pad=3)

    # Group headers above plot
    ax.text(0.5, ymax * 1.04, "Baselines", ha="center", va="bottom", fontsize=8.2, style="italic", color=INK_MUTED)
    ax.text(4.85, ymax * 1.04, "Auxiliary set (LwF)", ha="center", va="bottom", fontsize=8.2, style="italic", color=INK_MUTED)

    handles = [
        mpatches.Patch(facecolor=BAR_COLORS["general"], label="General"),
        mpatches.Patch(facecolor=BAR_COLORS["indomain"], label="In-Domain"),
        mpatches.Patch(facecolor=BAR_COLORS["cond"], label="Conditional"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.01),
        ncol=3,
        fontsize=8.3,
        handlelength=1.4,
        columnspacing=1.5,
    )

    fig.subplots_adjust(left=0.13, right=0.985, top=0.82, bottom=0.27)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


def plot_lwf_ref_bars_all(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(3.32, 4.80),
        sharex=True,
        gridspec_kw={"hspace": 0.30},
    )

    for i, (ax, dom) in enumerate(zip(axes, DOMAINS)):
        _draw_bars(ax, data["aux"], dom)
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 50, 100])
        ax.tick_params(axis="y", labelsize=6.8, length=0, pad=3)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.set_title(DOMAIN_TITLES[dom], fontsize=7.8, fontweight="bold", loc="left", pad=3)
        if i == 0:
            ax.text(0.5, 134, "Baselines", ha="center", va="bottom", fontsize=7.0, style="italic", color=INK_MUTED)
            ax.text(4.85, 134, "Auxiliary set (LwF)", ha="center", va="bottom", fontsize=7.0, style="italic", color=INK_MUTED)

    axes[-1].set_xticklabels([lbl for _, lbl, _ in AUX_SETS], rotation=42, ha="right", fontsize=6.9)
    fig.text(0.025, 0.52, "Misaligned (%)", va="center", ha="center", rotation="vertical", fontsize=7.8, color=INK_DARK)

    handles = [
        mpatches.Patch(facecolor=BAR_COLORS["general"], label="General"),
        mpatches.Patch(facecolor=BAR_COLORS["indomain"], label="In-domain"),
        mpatches.Patch(facecolor=BAR_COLORS["cond"], label="Conditional"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.995),
        ncol=3,
        fontsize=7.1,
        handlelength=1.2,
        columnspacing=1.1,
    )

    fig.subplots_adjust(left=0.16, right=0.985, top=0.87, bottom=0.14)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    from data_loader import load_main_data, load_qwen35_data

    out_root = Path(__file__).resolve().parent.parent / "new_template" / "figures"
    m = load_main_data()
    q = load_qwen35_data()
    plot_lwf_ref_bars_legal(m, out_root / "lwf_ref_bars_legal.pdf")
    plot_lwf_ref_bars_all(m, out_root / "lwf_ref_bars.pdf")
    plot_lwf_ref_bars_legal(q, out_root / "qwen35" / "lwf_ref_bars_legal.pdf")
    plot_lwf_ref_bars_all(q, out_root / "qwen35" / "lwf_ref_bars.pdf")
