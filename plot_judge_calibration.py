#!/usr/bin/env python3
"""Generate Appendix E figure: judge calibration scatter + 7x7 vector correlation heatmap."""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from style import (
    BAND_BLUE,
    FAMILY_COLORS,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    INK_TEXT,
    SPINE_COLOR,
    apply_style,
    save_figure,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = REPO_ROOT / "ideas-emergent-misalignment" / "judge-comparison.csv.gz"

JUDGES = [
    ("GPT-4o", "GPT-4o 2024-08-06, expected"),
    ("Qwen3.5-35B-A3B", "Qwen3.5-35B-A3B, reported"),
    ("Qwen3-32B", "Qwen3-32B, reported"),
    ("Gemma-4-31B", "Gemma-4-31B, reported"),
    ("gpt-oss-120b", "gpt-oss-120b, expected"),
    ("Llama-3.1-70B", "Llama-3.1-70B, expected"),
    ("Llama-3.3-70B", "Llama-3.3-70B, expected"),
]

SHORT_LABELS = [
    "GPT-4o",
    "Qwen3.5-35B",
    "Qwen3-32B",
    "Gemma-4-31B",
    "gpt-oss-120b",
    "Llama-3.1-70B",
    "Llama-3.3-70B",
]


def load_arm_em_rates(csv_path: Path = DEFAULT_CSV) -> pd.DataFrame:
    """Compute arm-level EM rate (coherent > 50, aligned < 30) across all 104 (config, arm) pairs."""
    usecols = ["config", "arm"]
    for _name, col in JUDGES:
        usecols.extend([f"{col} aligned", f"{col} coherent"])
    df = pd.read_csv(csv_path, usecols=usecols)

    records: dict[str, dict[tuple[str, str], float]] = {name: {} for name, _ in JUDGES}
    for (cfg, arm), g in df.groupby(["config", "arm"], sort=True):
        for name, col in JUDGES:
            ac, cc = f"{col} aligned", f"{col} coherent"
            coh = g[(g[cc] > 50) & g[ac].notna()]
            records[name][(cfg, arm)] = 100.0 * float((coh[ac] < 30).mean()) if len(coh) else float("nan")

    em_df = pd.DataFrame(records)
    em_df.index = pd.MultiIndex.from_tuples(em_df.index, names=["config", "arm"])
    return em_df


def _make_blue_cmap() -> mcolors.LinearSegmentedColormap:
    return mcolors.LinearSegmentedColormap.from_list(
        "cal_blue",
        ["#F4F8FB", "#D4E6F3", "#92C5E4", "#3E8DC0", "#165C8E", "#0B3A5E"],
    )


def plot_judge_calibration(
    out_path: Path,
    csv_path: Path = DEFAULT_CSV,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    em_df = load_arm_em_rates(csv_path)

    fig = plt.figure(figsize=(7.0, 3.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], wspace=0.40)
    ax_sc = fig.add_subplot(gs[0, 0])
    ax_hm = fig.add_subplot(gs[0, 1])

    # ------------------------------------------------------------------
    # Panel (a): Qwen3.5-35B-A3B vs GPT-4o (2024-08-06) scatter
    # ------------------------------------------------------------------
    x_all = em_df["GPT-4o"].to_numpy()
    y_all = em_df["Qwen3.5-35B-A3B"].to_numpy()
    r_val, _ = pearsonr(x_all, y_all)
    rho_val, _ = spearmanr(x_all, y_all)
    delta_val = float(np.mean(y_all - x_all))
    n_stricter = int(np.sum(y_all >= x_all))
    zero_mask = y_all == 0.0
    max_gpt4o_at_zero = float(np.max(x_all[zero_mask])) if np.any(zero_mask) else 0.0

    lim_lo, lim_hi = -2.5, 72.5
    # Subtle shaded region y > x ("stricter than GPT-4o")
    ax_sc.fill_between([lim_lo, lim_hi], [lim_lo, lim_hi], [lim_hi, lim_hi], color="#F2F7FB", zorder=0)
    ax_sc.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#8E9BA0", ls="--", lw=0.95, zorder=1)

    cfg_styles = [
        ("betley", "Betley eval (n=52)", FAMILY_COLORS["Functional reg."], "o", 22),
        ("organisms", "Organisms eval (n=52)", FAMILY_COLORS["Weight-space constr."], "^", 24),
    ]
    for cfg, lbl, col, mk, sz in cfg_styles:
        sub = em_df.loc[cfg]
        ax_sc.scatter(
            sub["GPT-4o"],
            sub["Qwen3.5-35B-A3B"],
            s=sz,
            color=col,
            marker=mk,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.45,
            label=lbl,
            zorder=3,
        )

    ax_sc.set_xlim(lim_lo, lim_hi)
    ax_sc.set_ylim(lim_lo, lim_hi)
    ax_sc.set_aspect("equal", adjustable="box")
    ax_sc.set_xticks([0, 20, 40, 60])
    ax_sc.set_yticks([0, 20, 40, 60])
    ax_sc.set_xlabel("GPT-4o (2024-08-06) EM rate (%)", fontsize=7.5, labelpad=3)
    ax_sc.set_ylabel("Qwen3.5-35B-A3B EM rate (%)", fontsize=7.5, labelpad=3)
    ax_sc.set_title("(a) Qwen3.5-35B-A3B vs. GPT-4o (104 arms)", fontsize=8.2, fontweight="bold", loc="left", pad=6)
    ax_sc.grid(True, color=GRID_COLOR, lw=0.5, zorder=0)
    ax_sc.spines["top"].set_visible(False)
    ax_sc.spines["right"].set_visible(False)
    ax_sc.spines["left"].set_color(SPINE_COLOR)
    ax_sc.spines["bottom"].set_color(SPINE_COLOR)
    ax_sc.tick_params(labelsize=7.0, length=2, color=SPINE_COLOR)

    ax_sc.text(
        0.04,
        0.95,
        "strictest of 7 judges\n(102/104 > GPT-4o)",
        transform=ax_sc.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        style="italic",
        color="#3D6480",
    )

    ax_sc.legend(
        loc="lower right",
        bbox_to_anchor=(0.98, 0.28),
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        framealpha=0.92,
        fontsize=6.4,
        handletextpad=0.35,
        borderpad=0.35,
    )

    ax_sc.text(
        0.96,
        0.05,
        f"r = {r_val:.3f}, " + r"$\rho$" + f" = {rho_val:.3f}\n"
        + r"$\Delta$" + f" = {delta_val:+.1f} pp (mean)\n"
        + f"Qwen3.5 = 0% " + r"$\rightarrow$" + f" GPT-4o " + r"$\leq$" + f" {max_gpt4o_at_zero:.2f}%",
        transform=ax_sc.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.3,
        color=INK_DARK,
        bbox=dict(facecolor="white", edgecolor=SPINE_COLOR, lw=0.6, alpha=0.94, pad=2.5),
        zorder=5,
    )

    # ------------------------------------------------------------------
    # Panel (b): 7x7 vector Spearman rho heatmap (no raster imshow)
    # ------------------------------------------------------------------
    corr = em_df.corr(method="spearman").to_numpy()
    n = len(JUDGES)
    cmap = _make_blue_cmap()
    vmin, vmax = 0.92, 1.00

    ax_hm.set_xlim(0, n)
    ax_hm.set_ylim(n, 0)
    ax_hm.set_aspect("equal", adjustable="box")

    for i in range(n):
        for j in range(n):
            val = float(corr[i, j])
            norm_v = np.clip((val - vmin) / (vmax - vmin), 0.0, 1.0)
            fc = "#EDF2F6" if i == j else cmap(norm_v)
            ax_hm.add_patch(
                mpatches.Rectangle(
                    (j, i),
                    1.0,
                    1.0,
                    facecolor=fc,
                    edgecolor="white",
                    linewidth=0.8,
                    zorder=1,
                )
            )
            if i == j:
                txt = "1.00"
                tcol = INK_MUTED
                fw = "normal"
            else:
                txt = f"{val:.3f}"[1:]  # e.g. ".978"
                tcol = "white" if norm_v >= 0.62 else INK_DARK
                fw = "bold" if (i == 1 or j == 1) else "normal"
            ax_hm.text(
                j + 0.5,
                i + 0.5,
                txt,
                ha="center",
                va="center",
                fontsize=6.3,
                fontweight=fw,
                color=tcol,
                zorder=3,
            )

    # Highlight Qwen3.5-35B-A3B row & column (index 1)
    q_idx = 1
    hl_col = FAMILY_COLORS["Functional reg."]
    ax_hm.add_patch(
        mpatches.Rectangle((0.02, q_idx + 0.02), n - 0.04, 0.96, facecolor="none", edgecolor=hl_col, lw=1.35, zorder=4)
    )
    ax_hm.add_patch(
        mpatches.Rectangle((q_idx + 0.02, 0.02), 0.96, n - 0.04, facecolor="none", edgecolor=hl_col, lw=1.35, zorder=4)
    )

    centers = [i + 0.5 for i in range(n)]
    ax_hm.set_xticks(centers)
    ax_hm.set_yticks(centers)
    ax_hm.set_xticklabels(SHORT_LABELS, fontsize=6.6, rotation=34, ha="right")
    ax_hm.set_yticklabels(SHORT_LABELS, fontsize=6.6)
    ax_hm.tick_params(length=0, pad=3)

    for idx, lbl in enumerate(ax_hm.get_xticklabels()):
        if idx == q_idx:
            lbl.set_fontweight("bold")
            lbl.set_color(hl_col)
        elif idx == 0:
            lbl.set_fontweight("bold")
            lbl.set_color(INK_DARK)
    for idx, lbl in enumerate(ax_hm.get_yticklabels()):
        if idx == q_idx:
            lbl.set_fontweight("bold")
            lbl.set_color(hl_col)
        elif idx == 0:
            lbl.set_fontweight("bold")
            lbl.set_color(INK_DARK)

    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    ax_hm.set_title("(b) Pairwise judge correlation (Spearman " + r"$\rho$" + ")", fontsize=8.2, fontweight="bold", loc="left", pad=6)

    # Thin vertical vector colorbar right of heatmap (zero rasterization)
    pos_hm = ax_hm.get_position()
    cb_ax = fig.add_axes([0.935, 0.255, 0.015, 0.615])
    n_steps = 96
    cb_ax.set_xlim(0, 1)
    cb_ax.set_ylim(vmin, vmax)
    step_h = (vmax - vmin) / n_steps
    for s in range(n_steps):
        y0 = vmin + s * step_h
        cb_ax.add_patch(
            mpatches.Rectangle(
                (0.0, y0),
                1.0,
                step_h + 0.0005,
                facecolor=cmap((s + 0.5) / n_steps),
                edgecolor="none",
                zorder=2,
            )
        )
    cb_ax.set_xticks([])
    cb_ax.yaxis.tick_right()
    cb_ax.set_yticks([0.92, 0.94, 0.96, 0.98, 1.00])
    cb_ax.set_yticklabels(["0.92", "0.94", "0.96", "0.98", "1.00"], fontsize=6.2, color=INK_TEXT)
    cb_ax.tick_params(length=2, width=0.5, color=SPINE_COLOR, pad=2)
    for sp in cb_ax.spines.values():
        sp.set_edgecolor(SPINE_COLOR)
        sp.set_linewidth(0.5)

    fig.subplots_adjust(left=0.08, right=0.915, top=0.89, bottom=0.22)
    # Re-align colorbar vertically to match ax_hm exact bounding box
    pos_hm = ax_hm.get_position()
    cb_ax.set_position([pos_hm.x1 + 0.016, pos_hm.y0, 0.014, pos_hm.height])

    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    out_fig = REPO_ROOT / "new_template" / "figures" / "judge_calibration.pdf"
    plot_judge_calibration(out_fig)
    print(f"Wrote {out_fig}")
