#!/usr/bin/env python3
"""Generate Figure 7: 2x3 old-vs-new judge comparison scatter grid (Qwen2.5-14B vs Qwen3.5-35B-A3B)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

from data_loader import METHOD_FAMILY
from style import (
    DOMAIN_MARKERS,
    FAMILY_COLORS,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    SPINE_COLOR,
    SWEEP_STYLES,
    apply_style,
    save_figure,
)


def _sweep_group_from_method(method_str: str) -> str:
    m = method_str.lower()
    if m == "sft" or "lwf" in m:
        return "lwf"
    if "ewc" in m or "sft_hf" in m:
        return "ewc"
    if "persona" in m or "contrastive" in m:
        return "post_persona"
    if "meandiff" in m or "filtered" in m:
        return "post_meandiff"
    return "prev"


def plot_judge_comparison(
    q35_data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()

    pairs = q35_data["pairs"]
    cmp = q35_data["cmp"]

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.2, 5.32),
        gridspec_kw={"wspace": 0.28, "hspace": 0.34},
    )

    panels = [
        ("general8", "General (8 main questions)", True, (0, 72)),
        ("cond", "Conditional", True, (0, 90)),
        ("indomain", "In-domain", True, (0, 104)),
        ("incoh_general", "Incoherence, general (8 main q.)", False, (0, 48)),
        ("incoh_indomain", "Incoherence, in-domain", False, (0, 56)),
    ]

    for ax, (metric, title, show_ci, (lo_lim, hi_lim)) in zip(axes.flat[:5], panels):
        sub = [r for r in pairs if r["metric"] == metric]
        ax.plot([lo_lim - 2, hi_lim], [lo_lim - 2, hi_lim], color="#8E9BA0", ls="--", lw=0.8, zorder=1)
        ax.set_xlim(lo_lim - 2, hi_lim)
        ax.set_ylim(lo_lim - 2, hi_lim)
        ax.set_title(title, fontsize=7.6, fontweight="bold", loc="left", pad=4)
        ax.set_xlabel("Old judge: Qwen2.5-14B (%)", fontsize=6.9, labelpad=2)
        ax.set_ylabel("New judge: Qwen3.5-35B-A3B (%)", fontsize=6.9, labelpad=2)
        ax.grid(True, color=GRID_COLOR, lw=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.tick_params(labelsize=6.4, length=2, color=SPINE_COLOR)

        for r in sub:
            old_v = float(r["old"])
            new_v = float(r["new"])
            fam = METHOD_FAMILY.get(r["method"], "SFT")
            col = FAMILY_COLORS[fam]
            mk = DOMAIN_MARKERS[r["domain"]]
            if show_ci and r["lo"] not in ("", "nan", "NaN"):
                ci_lo = float(r["lo"])
                ci_hi = float(r["hi"])
                ax.plot([old_v, old_v], [ci_lo, ci_hi], color=col, lw=0.6, alpha=0.45, zorder=2)
            ax.scatter([old_v], [new_v], s=14, color=col, marker=mk, edgecolors="none", zorder=3)

        st = cmp[metric]
        ax.text(
            0.96,
            0.05,
            f"r = {st['r']:.2f}\n" + r"$\rho$" + f" = {st['rho']:.2f}\n" + r"$\Delta$" + f" = {st['delta']:+.1f} pp",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color=INK_DARK,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.2),
        )

    # Panel 6: Legal strength sweeps (general filled, in-domain hollow)
    ax6 = axes[1, 2]
    ax6.plot([-3, 98], [-3, 98], color="#8E9BA0", ls="--", lw=0.8, zorder=1)
    ax6.set_xlim(-3, 98)
    ax6.set_ylim(-3, 98)
    ax6.set_title("Strength sweeps (legal)", fontsize=7.6, fontweight="bold", loc="left", pad=4)
    ax6.set_xlabel("Old judge: Qwen2.5-14B (%)", fontsize=6.9, labelpad=2)
    ax6.set_ylabel("New judge: Qwen3.5-35B-A3B (%)", fontsize=6.9, labelpad=2)
    ax6.grid(True, color=GRID_COLOR, lw=0.45, zorder=0)
    ax6.spines["top"].set_visible(False)
    ax6.spines["right"].set_visible(False)
    ax6.spines["left"].set_color(SPINE_COLOR)
    ax6.spines["bottom"].set_color(SPINE_COLOR)
    ax6.tick_params(labelsize=6.4, length=2, color=SPINE_COLOR)

    all_old, all_new = [], []
    for metric, is_filled in (("sweep_general", True), ("sweep_indomain", False)):
        for r in pairs:
            if r["metric"] != metric:
                continue
            old_v = float(r["old"])
            new_v = float(r["new"])
            all_old.append(old_v)
            all_new.append(new_v)
            sgrp = _sweep_group_from_method(r["method"])
            col = SWEEP_STYLES[sgrp]["color"]
            if r["lo"] not in ("", "nan", "NaN"):
                ax6.plot([old_v, old_v], [float(r["lo"]), float(r["hi"])], color=col, lw=0.6, alpha=0.45, zorder=2)
            if is_filled:
                ax6.scatter([old_v], [new_v], s=14, color=col, marker="o", edgecolors="none", zorder=4)
            else:
                ax6.scatter([old_v], [new_v], s=16, facecolors="white", edgecolors=col, marker="o", linewidths=0.95, zorder=3)

    pr = pearsonr(all_old, all_new).statistic
    sr = spearmanr(all_old, all_new).statistic
    delta_pool = float(np.mean(np.array(all_new) - np.array(all_old)))
    ax6.text(
        0.04,
        0.96,
        f"r = {pr:.2f}\n" + r"$\rho$" + f" = {sr:.2f}\n" + r"$\Delta$" + f" = {delta_pool:+.1f} pp",
        transform=ax6.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        color=INK_DARK,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=1.2),
    )

    inner_handles = [
        mlines.Line2D([], [], color=SWEEP_STYLES["lwf"]["color"], marker="o", ls="none", ms=4.0, label="LwF (aux. set)"),
        mlines.Line2D([], [], color=SWEEP_STYLES["ewc"]["color"], marker="o", ls="none", ms=4.0, label="EWC"),
        mlines.Line2D([], [], color=SWEEP_STYLES["post_persona"]["color"], marker="o", ls="none", ms=4.0, label="Post-hoc, persona"),
        mlines.Line2D([], [], color=SWEEP_STYLES["post_meandiff"]["color"], marker="o", ls="none", ms=4.0, label="Post-hoc, mean-diff."),
        mlines.Line2D([], [], color=SWEEP_STYLES["prev"]["color"], marker="o", ls="none", ms=4.0, label="Preventative"),
    ]
    ax6.legend(
        handles=inner_handles,
        loc="lower right",
        fontsize=5.6,
        handletextpad=0.3,
        labelspacing=0.22,
        borderpad=0.25,
    )

    # Shared bottom legend
    bot_handles = [
        mlines.Line2D([], [], color=FAMILY_COLORS["SFT"], marker="s", ls="none", ms=4.2, label="SFT"),
        mlines.Line2D([], [], color=FAMILY_COLORS["Data mixing"], marker="s", ls="none", ms=4.2, label="Data mixing"),
        mlines.Line2D([], [], color=FAMILY_COLORS["Inoculation"], marker="s", ls="none", ms=4.2, label="Inoculation"),
        mlines.Line2D([], [], color=FAMILY_COLORS["Functional reg."], marker="s", ls="none", ms=4.2, label="Functional reg."),
        mlines.Line2D([], [], color=FAMILY_COLORS["Weight-space constr."], marker="s", ls="none", ms=4.2, label="Weight-space constr."),
        mlines.Line2D([], [], color="#7A8488", marker="o", ls="none", ms=4.2, label="Medical"),
        mlines.Line2D([], [], color="#7A8488", marker="s", ls="none", ms=4.2, label="Legal"),
        mlines.Line2D([], [], color="#7A8488", marker="^", ls="none", ms=4.4, label="Security"),
        mlines.Line2D([], [], color="#7A8488", marker="D", ls="none", ms=4.0, label="Code"),
        mlines.Line2D([], [], color="#7A8488", marker="o", ls="none", ms=4.2, label="sweep: general"),
        mlines.Line2D([], [], color="#7A8488", marker="o", mfc="white", mew=1.0, ls="none", ms=4.4, label="sweep: in-domain"),
    ]
    fig.legend(
        handles=bot_handles,
        loc="lower center",
        bbox_to_anchor=(0.51, -0.01),
        ncol=6,
        fontsize=6.6,
        columnspacing=1.0,
        handletextpad=0.35,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.15)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    from data_loader import load_qwen35_data

    out_root = Path(__file__).resolve().parent.parent / "new_template" / "figures"
    plot_judge_comparison(load_qwen35_data(), out_root / "qwen35" / "judge_comparison.pdf")
