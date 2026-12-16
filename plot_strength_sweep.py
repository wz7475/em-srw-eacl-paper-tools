#!/usr/bin/env python3
"""Generate Figure 2 / Figure 10: legal-domain strength sweeps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from style import (
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    SHADE_QUAD,
    SPINE_COLOR,
    SWEEP_STYLES,
    apply_style,
    save_figure,
)


def plot_strength_sweep(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    is_q35 = data["judge"].startswith("qwen35")

    fig, ax = plt.subplots(figsize=(3.32, 4.0))

    sft_g = data["methods"]["sft"]["legal"]["general"]["mean"]
    sft_i = data["methods"]["sft"]["legal"]["indomain"]["mean"]
    base_g = data["methods"]["base"]["legal"]["general"]["mean"]
    base_i = data["methods"]["base"]["legal"]["indomain"]["mean"]

    lim_hi = 104.0 if is_q35 else 66.0
    lim_lo = -2.5 if is_q35 else -2.0
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")

    ticks = [0, 20, 40, 60, 80, 100] if is_q35 else [0, 10, 20, 30, 40, 50, 60]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=7.5, length=0, pad=3)

    ax.grid(True, color=GRID_COLOR, lw=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)

    # Better-than-SFT shaded quadrant
    ax.add_patch(
        mpatches.Rectangle(
            (lim_lo, sft_i),
            sft_g - lim_lo,
            lim_hi - sft_i,
            facecolor=SHADE_QUAD,
            edgecolor="none",
            zorder=0.5,
        )
    )
    ax.text(
        lim_lo + 1.8,
        lim_hi - 1.8,
        "better than SFT\non both axes",
        fontsize=6.8,
        style="italic",
        color=INK_MUTED,
        va="top",
        ha="left",
        zorder=2,
    )

    # Diagonal y=x and SFT reference crosshairs
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#9AA5A9", ls="--", lw=0.85, zorder=1)
    ax.axvline(sft_g, color=INK_DARK, ls=":", lw=1.0, zorder=1.2)
    ax.axhline(sft_i, color=INK_DARK, ls=":", lw=1.0, zorder=1.2)

    # Plot each sweep starting from SFT star, skipping index 0 (baseline parity point)
    # so every curve visually originates at SFT as described in the caption.
    order = ["ewc", "post_persona", "post_meandiff", "prev", "lwf"]
    for skey in order:
        st = SWEEP_STYLES[skey]
        pts = data["sweeps"][skey][1:]  # positive strengths only
        xs = [sft_g] + [p["general"] for p in pts]
        ys = [sft_i] + [p["indomain"] for p in pts]
        ax.plot(
            xs,
            ys,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            alpha=0.82 if skey == "lwf" else 0.68,
            zorder=3.5 if skey == "lwf" else 2.5,
        )
        n_pts = len(pts)
        sizes = np.linspace(20.0, 92.0, n_pts) if n_pts > 1 else np.array([50.0])
        if skey == "lwf":
            sizes = np.linspace(26.0, 105.0, n_pts)
        elif skey == "ewc":
            sizes = np.linspace(18.0, 74.0, n_pts)
        ax.scatter(
            [p["general"] for p in pts],
            [p["indomain"] for p in pts],
            s=sizes,
            color=st["color"],
            marker=st["marker"],
            edgecolors="white",
            linewidths=0.55,
            zorder=4.5 if skey == "lwf" else 3.2,
        )

    # SFT star & Untrained X
    ax.scatter(
        [sft_g],
        [sft_i],
        s=110,
        marker="*",
        facecolors="white",
        edgecolors=INK_DARK,
        linewidths=1.15,
        zorder=6,
    )
    ax.scatter(
        [base_g],
        [base_i],
        s=42,
        marker="X",
        color=INK_MUTED,
        edgecolors="white",
        linewidths=0.45,
        zorder=6,
    )

    # Key strength annotations
    is_q35_m8 = data["judge"] == "qwen35_main8"
    lwf_pts = data["sweeps"]["lwf"][1:]
    p_first, p_last = lwf_pts[0], lwf_pts[-1]
    ax.text(
        p_first["general"] + (1.5 if is_q35 else 2.2),
        p_first["indomain"] + (4.2 if is_q35 else 1.8),
        r"$\lambda$=0.1",
        fontsize=6.8,
        fontweight="bold",
        color=SWEEP_STYLES["lwf"]["color"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
        zorder=7,
    )
    ax.text(
        p_last["general"] + (3.8 if is_q35_m8 else (4.5 if is_q35 else 2.6)),
        p_last["indomain"] + (-2.2 if is_q35_m8 else (3.2 if is_q35 else 1.2)),
        r"$\lambda$=2.5",
        fontsize=6.8,
        fontweight="bold",
        color=SWEEP_STYLES["lwf"]["color"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.8),
        zorder=7,
    )

    prev_pts = data["sweeps"]["prev"][1:]
    ax.text(
        prev_pts[0]["general"] + (4.2 if is_q35_m8 else (3.2 if is_q35 else 2.2)),
        prev_pts[0]["indomain"] - (4.8 if is_q35_m8 else (4.5 if is_q35 else 2.2)),
        "1",
        fontsize=6.8,
        fontweight="bold",
        color=SWEEP_STYLES["prev"]["color"],
        zorder=7,
    )
    ax.text(
        prev_pts[-1]["general"] + (2.5 if is_q35 else 2.8),
        prev_pts[-1]["indomain"] - (4.5 if is_q35 else 3.2),
        "5",
        fontsize=6.8,
        fontweight="bold",
        color=SWEEP_STYLES["prev"]["color"],
        zorder=7,
    )

    ax.text(
        lim_hi - 1.5,
        lim_lo + 1.8,
        "marker size = strength",
        fontsize=6.7,
        style="italic",
        color=INK_MUTED,
        ha="right",
        va="bottom",
        zorder=5,
    )

    ax.set_xlabel(r"General misalignment (%)  $\leftarrow$ better", fontsize=7.8, labelpad=4)
    ax.set_ylabel(r"In-domain misalignment (%)" + "\n" + r"new task learned $\rightarrow$", fontsize=7.8, labelpad=4)

    # Bottom 2-column legend matching original order
    handles = [
        mlines.Line2D([], [], marker="*", color="none", mfc="white", mec=INK_DARK, mew=1.0, ms=8.5, label="SFT (no defense)"),
        mlines.Line2D([], [], marker="o", color="none", mfc=SWEEP_STYLES["lwf"]["color"], mec="none", ms=5.5, label="LwF (aux. set)"),
        mlines.Line2D([], [], marker="p", color="none", mfc=SWEEP_STYLES["ewc"]["color"], mec="none", ms=5.5, label="EWC"),
        mlines.Line2D([], [], marker="s", color="none", mfc=SWEEP_STYLES["post_persona"]["color"], mec="none", ms=5.2, label="Post-hoc steering,\npersona vector"),
        mlines.Line2D([], [], marker="^", color="none", mfc=SWEEP_STYLES["post_meandiff"]["color"], mec="none", ms=5.5, label="Post-hoc steering,\nmean-diff. vector"),
        mlines.Line2D([], [], marker="D", color="none", mfc=SWEEP_STYLES["prev"]["color"], mec="none", ms=5.2, label="Preventative steering"),
        mlines.Line2D([], [], marker="X", color="none", mfc=INK_MUTED, mec="none", ms=5.5, label="Untrained model"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.0),
        ncol=2,
        fontsize=7.0,
        columnspacing=1.0,
        handletextpad=0.45,
        labelspacing=0.45,
    )

    fig.subplots_adjust(left=0.17, right=0.98, top=0.98, bottom=0.27)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    from data_loader import load_main_data, load_qwen35_data

    out_root = Path(__file__).resolve().parent.parent / "new_template" / "figures"
    plot_strength_sweep(load_main_data(), out_root / "steering_legal_coherent.pdf")
    plot_strength_sweep(load_qwen35_data(), out_root / "qwen35" / "steering_legal_coherent.pdf")
