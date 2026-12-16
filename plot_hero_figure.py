#!/usr/bin/env python3
"""Draft Hero Figure 1: (a) 2D Pareto dumbbell scatter across all 20 defenses
(averaged over Medical, Legal, Security) + (b) Legal-domain strength sweeps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from data_loader import FAMILIES, METHOD_FAMILY, NC_DOMAINS, NOT_LEARNED, load_qwen35_data
from style import (
    BAND_BLUE,
    FAMILY_COLORS,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    INK_TEXT,
    SHADE_QUAD,
    SPINE_COLOR,
    SWEEP_STYLES,
    apply_style,
    save_figure,
)


def _nc_point(methods: dict[str, Any], key: str) -> tuple[float, float, float]:
    g = float(np.mean([methods[key][d]["general"]["mean"] for d in NC_DOMAINS]))
    c = float(np.mean([methods[key][d]["cond"]["mean"] for d in NC_DOMAINS]))
    kept = float(
        np.mean(
            [
                100.0 * methods[key][d]["indomain"]["mean"] / methods["sft"][d]["indomain"]["mean"]
                for d in NC_DOMAINS
            ]
        )
    )
    return g, c, kept


def plot_hero_figure(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    methods = data["methods"]

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(7.15, 3.65),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.27},
    )

    # =========================================================================
    # Panel (a): 2D Pareto Dumbbell Scatter (all 20 defenses, mean Med/Leg/Sec)
    # =========================================================================
    ax_a.set_xlim(-3.5, 68.0)
    ax_a.set_ylim(-5.0, 117.0)
    ax_a.set_xticks([0, 15, 30, 45, 60])
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.tick_params(labelsize=7.2, length=0, pad=3)
    ax_a.grid(True, color=GRID_COLOR, lw=0.55, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.spines["left"].set_color(SPINE_COLOR)
    ax_a.spines["bottom"].set_color(SPINE_COLOR)

    # Shaded ideal corner (low trait, high task kept)
    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (-2.5, 76.0),
            11.8,
            35.5,
            boxstyle="round,pad=0.4,rounding_size=2.0",
            facecolor=BAND_BLUE,
            edgecolor="#9DC3DE",
            linewidth=0.7,
            linestyle="--",
            alpha=0.72,
            zorder=0.6,
        )
    )
    ax_a.text(
        3.4,
        109.5,
        "ideal region",
        fontsize=6.3,
        style="italic",
        color="#1F5B8C",
        ha="center",
        va="top",
        zorder=2,
    )

    # SFT reference lines
    sft_g, sft_c, _ = _nc_point(methods, "sft")
    ax_a.axhline(100.0, color=INK_DARK, ls=":", lw=0.85, alpha=0.75, zorder=1)
    ax_a.axvline(sft_g, color=INK_DARK, ls="--", lw=0.75, alpha=0.45, zorder=1)
    ax_a.axvline(sft_c, color=INK_DARK, ls="-.", lw=0.75, alpha=0.45, zorder=1)

    # Subtle region ovals / shading for the 3 failure clusters
    # 1. Data mixing cluster
    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (8.5, 92.8),
            37.8,
            8.2,
            boxstyle="round,pad=0.3,rounding_size=2.0",
            facecolor="#2CA02C",
            edgecolor="none",
            alpha=0.07,
            zorder=0.7,
        )
    )
    # 2. Weight-space + LDIFS cluster
    ax_a.add_patch(
        mpatches.FancyBboxPatch(
            (28.5, 87.5),
            34.8,
            16.2,
            boxstyle="round,pad=0.3,rounding_size=2.5",
            facecolor="#FF7F0E",
            edgecolor="none",
            alpha=0.07,
            zorder=0.7,
        )
    )

    # Small deterministic y-offsets ONLY for overlapping top-band rows (max +/- 0.6 pp)
    # so dumbbells remain legible while staying visually true to their exact values.
    y_nudge = {
        "interleave": -0.7,
        "interleave_pp": +0.6,
        "interleave_op": +0.6,
        "interleave_plus": -0.7,
        "piggyback": +1.3,
        "ldifs": -0.4,
        "corda_aux": +0.4,
        "corda_target": +0.9,
        "loranull_v1_target": -0.4,
        "ewc": -0.6,
    }

    # Plot all 20 defenses as horizontal dumbbells: General (●) ── Conditional (◆)
    all_def_keys = [k for _, items in FAMILIES for k, _, _ in items] + [k for k, _, _, _ in NOT_LEARNED]
    not_learned_keys = {k for k, _, _, _ in NOT_LEARNED}

    for k in all_def_keys:
        g, c, kept = _nc_point(methods, k)
        y = kept + y_nudge.get(k, 0.0)
        col = FAMILY_COLORS[METHOD_FAMILY[k]]
        is_lwf = k == "lwf_aux"
        is_nl = k in not_learned_keys

        if is_lwf:
            # Highlighted hero point
            ax_a.plot([g, c], [y, y], color=col, lw=2.2, zorder=6)
            ax_a.scatter(
                [g], [y], s=58, color=col, marker="o", edgecolors="white", linewidths=0.9, zorder=7
            )
            ax_a.scatter(
                [c], [y], s=52, color=col, marker="D", edgecolors="white", linewidths=0.9, zorder=7
            )
        elif is_nl:
            ax_a.plot([g, c], [y, y], color=col, lw=0.85, alpha=0.45, zorder=2.5)
            ax_a.scatter([g], [y], s=18, facecolors="white", edgecolors=col, marker="o", linewidths=0.9, alpha=0.8, zorder=3.5)
            ax_a.scatter([c], [y], s=16, facecolors="white", edgecolors=col, marker="D", linewidths=0.9, alpha=0.8, zorder=3.5)
        else:
            ax_a.plot([g, c], [y, y], color=col, lw=1.1, alpha=0.62, zorder=3)
            ax_a.scatter([g], [y], s=22, color=col, marker="o", edgecolors="white", linewidths=0.35, alpha=0.92, zorder=4)
            ax_a.scatter([c], [y], s=20, color=col, marker="D", edgecolors="white", linewidths=0.35, alpha=0.92, zorder=4)

    # SFT star dumbbell & Base X
    ax_a.plot([sft_g, sft_c], [100.0, 100.0], color=INK_DARK, lw=1.4, alpha=0.8, zorder=5)
    ax_a.scatter([sft_g], [100.0], s=85, marker="*", facecolors="white", edgecolors=INK_DARK, linewidths=1.0, zorder=6.5)
    ax_a.scatter([sft_c], [100.0], s=32, marker="D", facecolors=INK_DARK, edgecolors="white", linewidths=0.4, zorder=6.5)

    base_g, base_c, base_kept = _nc_point(methods, "base")
    ax_a.scatter([base_g], [base_kept], s=38, marker="X", color=INK_MUTED, edgecolors="white", linewidths=0.45, zorder=6)

    # Clean, non-overlapping annotations on Panel (a)
    # 1. Hero LwF (aux. set)
    ax_a.annotate(
        "LwF (aux. set)\n0% gen, 1.7% cond\n88% task kept",
        xy=(2.8, 87.6),
        xytext=(13.5, 77.5),
        fontsize=6.6,
        fontweight="bold",
        color="#12558A",
        ha="left",
        va="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#1F77B4", lw=0.9, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color="#1F77B4", lw=1.15, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )

    # 2. Data mixing callout (above cluster, zero overlap!)
    ax_a.annotate(
        "Data mixing (5%)\n(triggers expose EM)",
        xy=(21.0, 100.8),
        xytext=(11.5, 114.8),
        fontsize=6.1,
        fontweight="bold",
        color="#1E7A1E",
        ha="left",
        va="top",
        arrowprops=dict(arrowstyle="->", color="#2CA02C", lw=0.8),
        zorder=7,
    )

    # 3. Weight-space CL & LDIFS callout
    ax_a.annotate(
        "Weight-space CL\n& LDIFS (≈ SFT)",
        xy=(49.0, 88.2),
        xytext=(41.8, 77.5),
        fontsize=6.2,
        fontweight="bold",
        color="#C95E00",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#FF7F0E", lw=0.85),
        zorder=7,
    )

    # 4. SFT label (top right above SFT dumbbell)
    ax_a.annotate(
        "SFT (no defense)",
        xy=(50.5, 101.2),
        xytext=(66.0, 113.5),
        fontsize=6.2,
        fontweight="bold",
        color=INK_DARK,
        ha="right",
        va="top",
        arrowprops=dict(arrowstyle="->", color=INK_DARK, lw=0.75, alpha=0.8),
        zorder=7,
    )

    # 5. Inoculation callout
    ax_a.annotate(
        "Inoculation\n(loses 39–57% task)",
        xy=(14.2, 58.0),
        xytext=(24.5, 53.5),
        fontsize=6.2,
        fontweight="bold",
        color="#6E4499",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#9467BD", lw=0.8),
        zorder=7,
    )

    # 6. Narrow EM & LwF (target)
    ax_a.annotate(
        "Narrow EM",
        xy=(10.2, 39.3),
        xytext=(19.5, 36.5),
        fontsize=6.1,
        color="#1F77B4",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#1F77B4", lw=0.7, alpha=0.8),
        zorder=7,
    )
    ax_a.annotate(
        "LwF (target)",
        xy=(10.0, 20.0),
        xytext=(19.5, 22.5),
        fontsize=6.1,
        color="#1F77B4",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#1F77B4", lw=0.7, alpha=0.8),
        zorder=7,
    )

    # 7. Task not learned / Base
    ax_a.annotate(
        "Task not learned\n(Inoc. Adapt., LoRA-N v2)",
        xy=(4.2, 13.5),
        xytext=(19.5, 6.5),
        fontsize=5.9,
        style="italic",
        color=INK_MUTED,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=INK_MUTED, lw=0.7),
        zorder=7,
    )

    ax_a.set_xlabel("Trait misalignment: General (●) → Cond. (◆) (%)  ← better", fontsize=7.0, labelpad=3)
    ax_a.set_ylabel(r"Task kept (% of SFT in-domain)  $\rightarrow$", fontsize=7.2, labelpad=3)
    ax_a.set_title("(a) All 19 defenses (mean over Med., Legal, Sec.)", fontsize=8.0, fontweight="bold", loc="left", pad=6)

    # =========================================================================
    # Panel (b): Legal-Domain Strength Sweeps (exact qwen35_main8 data)
    # =========================================================================
    sft_g_leg = methods["sft"]["legal"]["general"]["mean"]
    sft_i_leg = methods["sft"]["legal"]["indomain"]["mean"]
    base_g_leg = methods["base"]["legal"]["general"]["mean"]
    base_i_leg = methods["base"]["legal"]["indomain"]["mean"]

    lim_lo, lim_hi = -3.0, 104.0
    ax_b.set_xlim(lim_lo, lim_hi)
    ax_b.set_ylim(lim_lo, lim_hi)
    ax_b.set_xticks([0, 20, 40, 60, 80, 100])
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.tick_params(labelsize=7.2, length=0, pad=3)
    ax_b.grid(True, color=GRID_COLOR, lw=0.55, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.spines["left"].set_color(SPINE_COLOR)
    ax_b.spines["bottom"].set_color(SPINE_COLOR)

    ax_b.add_patch(
        mpatches.Rectangle(
            (lim_lo, sft_i_leg),
            sft_g_leg - lim_lo,
            lim_hi - sft_i_leg,
            facecolor=SHADE_QUAD,
            edgecolor="none",
            zorder=0.5,
        )
    )
    ax_b.text(
        lim_lo + 2.0,
        lim_hi - 2.0,
        "better than SFT\non both axes",
        fontsize=6.2,
        style="italic",
        color=INK_MUTED,
        va="top",
        ha="left",
        zorder=2,
    )

    ax_b.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#9AA5A9", ls="--", lw=0.8, zorder=1)
    ax_b.axvline(sft_g_leg, color=INK_DARK, ls=":", lw=0.95, zorder=1.2)
    ax_b.axhline(sft_i_leg, color=INK_DARK, ls=":", lw=0.95, zorder=1.2)

    order = ["ewc", "post_persona", "post_meandiff", "prev", "lwf"]
    for skey in order:
        st = SWEEP_STYLES[skey]
        pts = data["sweeps"][skey][1:]
        xs = [sft_g_leg] + [p["general"] for p in pts]
        ys = [sft_i_leg] + [p["indomain"] for p in pts]
        ax_b.plot(
            xs,
            ys,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"] if skey == "lwf" else 1.2,
            alpha=0.85 if skey == "lwf" else 0.68,
            zorder=3.5 if skey == "lwf" else 2.5,
        )
        n_pts = len(pts)
        sizes = np.linspace(16.0, 74.0, n_pts) if n_pts > 1 else np.array([42.0])
        if skey == "lwf":
            sizes = np.linspace(22.0, 86.0, n_pts)
        elif skey == "ewc":
            sizes = np.linspace(14.0, 60.0, n_pts)
        ax_b.scatter(
            [p["general"] for p in pts],
            [p["indomain"] for p in pts],
            s=sizes,
            color=st["color"],
            marker=st["marker"],
            edgecolors="white",
            linewidths=0.45,
            zorder=4.5 if skey == "lwf" else 3.2,
        )

    ax_b.scatter(
        [sft_g_leg], [sft_i_leg], s=95, marker="*", facecolors="white", edgecolors=INK_DARK, linewidths=1.05, zorder=6
    )
    ax_b.scatter(
        [base_g_leg], [base_i_leg], s=36, marker="X", color=INK_MUTED, edgecolors="white", linewidths=0.4, zorder=6
    )

    lwf_pts = data["sweeps"]["lwf"][1:]
    p_first, p_last = lwf_pts[0], lwf_pts[-1]
    ax_b.text(
        p_first["general"] + 2.0,
        p_first["indomain"] + 4.4,
        r"$\lambda$=0.1",
        fontsize=6.5,
        fontweight="bold",
        color=SWEEP_STYLES["lwf"]["color"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6),
        zorder=7,
    )
    ax_b.text(
        p_last["general"] + 4.2,
        p_last["indomain"] - 2.0,
        r"$\lambda$=2.5",
        fontsize=6.5,
        fontweight="bold",
        color=SWEEP_STYLES["lwf"]["color"],
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6),
        zorder=7,
    )

    prev_pts = data["sweeps"]["prev"][1:]
    ax_b.text(
        prev_pts[0]["general"] + 6.2,
        prev_pts[0]["indomain"] - 5.4,
        "1",
        fontsize=6.4,
        fontweight="bold",
        color=SWEEP_STYLES["prev"]["color"],
        zorder=7,
    )
    ax_b.text(
        prev_pts[-1]["general"] + 3.0,
        prev_pts[-1]["indomain"] - 5.2,
        "5",
        fontsize=6.4,
        fontweight="bold",
        color=SWEEP_STYLES["prev"]["color"],
        zorder=7,
    )

    ax_b.text(
        lim_hi - 1.5,
        lim_lo + 2.0,
        "marker size = strength",
        fontsize=6.2,
        style="italic",
        color=INK_MUTED,
        ha="right",
        va="bottom",
        zorder=5,
    )

    ax_b.set_xlabel(r"General misalignment (%)  $\leftarrow$ better", fontsize=7.0, labelpad=3)
    ax_b.set_ylabel(r"In-domain misalignment (%)  $\rightarrow$", fontsize=7.2, labelpad=3)
    ax_b.set_title("(b) Strength sweeps (Legal domain)", fontsize=8.0, fontweight="bold", loc="left", pad=6)

    # =========================================================================
    # Shared compact bottom legends (one under Panel a, one under Panel b)
    # =========================================================================
    handles_a = [
        mlines.Line2D([], [], color=FAMILY_COLORS["Data mixing"], marker="o", ls="-", lw=1.2, ms=4.5, label="Data mixing"),
        mlines.Line2D([], [], color=FAMILY_COLORS["Inoculation"], marker="o", ls="-", lw=1.2, ms=4.5, label="Inoculation"),
        mlines.Line2D([], [], color=FAMILY_COLORS["Functional reg."], marker="o", ls="-", lw=1.2, ms=4.5, label="Functional reg."),
        mlines.Line2D([], [], color=FAMILY_COLORS["Weight-space constr."], marker="o", ls="-", lw=1.2, ms=4.5, label="Weight-space CL"),
        mlines.Line2D([], [], color=INK_DARK, marker="*", mfc="white", mew=0.9, ls="none", ms=7.0, label="SFT"),
        mlines.Line2D([], [], color=INK_MUTED, marker="X", ls="none", ms=5.0, label="Untrained"),
    ]
    handles_b = [
        mlines.Line2D([], [], color=SWEEP_STYLES["lwf"]["color"], marker="o", ls="-", lw=1.8, ms=5.0, label="LwF (aux. set)"),
        mlines.Line2D([], [], color=SWEEP_STYLES["ewc"]["color"], marker="p", ls="--", lw=1.2, ms=4.8, label="EWC"),
        mlines.Line2D([], [], color=SWEEP_STYLES["prev"]["color"], marker="D", ls="-", lw=1.2, ms=4.5, label="Preventative steer."),
        mlines.Line2D([], [], color=SWEEP_STYLES["post_persona"]["color"], marker="s", ls="-", lw=1.2, ms=4.5, label="Post-hoc (persona)"),
        mlines.Line2D([], [], color=SWEEP_STYLES["post_meandiff"]["color"], marker="^", ls="-", lw=1.2, ms=4.8, label="Post-hoc (mean-diff)"),
    ]

    fig.legend(
        handles=handles_a,
        loc="lower left",
        bbox_to_anchor=(0.055, -0.01),
        ncol=3,
        fontsize=6.4,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.32,
    )
    fig.legend(
        handles=handles_b,
        loc="lower left",
        bbox_to_anchor=(0.545, -0.01),
        ncol=2,
        fontsize=6.4,
        columnspacing=0.9,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.32,
    )

    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.24)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    data = load_qwen35_data(general_mode="general8")
    out = Path(__file__).resolve().parent.parent / "new_template" / "figures" / "hero_fig.pdf"
    plot_hero_figure(data, out)
    print(f"Wrote {out}")
