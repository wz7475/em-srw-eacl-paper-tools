#!/usr/bin/env python3
"""Generate 3-pane strength-sweep figure (Medical, Security, Code) in Figure 2 ACL style.

Outputs:
  - new_template/figures/steering_other_domains_coherent.pdf (true vector PDF calibrated to ACL \\textwidth)
  - ideas-emergent-misalignment/strengh_sweeps_other_domains.png (300 DPI raster draft)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from data_loader import (
    KATCHER_DIR,
    MDSTEER_DIR,
    PSTEER_DIR,
    _csv_filename,
    _resolve_csv,
    eval_csv_stats,
)
from style import (
    DOMAIN_TITLES,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    SHADE_QUAD,
    SPINE_COLOR,
    SWEEP_STYLES,
    apply_style,
    save_figure,
)

MIN_COH_N = 10  # Drop collapsed points (<10 coherent responses, e.g., sec mdsteer a=6 n_coh=2, code a=4/6 n_coh=0)


def load_domain_sweeps(dom: str) -> dict[str, Any]:
    def _pt(root: Path, tok: str, label: str, strength: float) -> dict[str, Any]:
        fn = _csv_filename(dom, tok)
        g = eval_csv_stats(_resolve_csv(root, "main", fn), n_boot=50, seed=77)
        ind = eval_csv_stats(_resolve_csv(root, f"domain_{dom}", fn), n_boot=50, seed=78)
        return {
            "label": label,
            "strength": strength,
            "general": g["mean"],
            "indomain": ind["mean"],
            "n_coh_gen": g["n_coh"],
            "n_coh_ind": ind["n_coh"],
        }

    lwf_suffix = "-every1" if dom == "legal" else ""
    sft = _pt(KATCHER_DIR, "sft", "0 (SFT)", 0.0)
    base = _pt(KATCHER_DIR, "__base__", "Untrained", 0.0)

    raw_sweeps = {
        "lwf": [
            _pt(KATCHER_DIR, f"lwf-oasst1-kw{w:g}{lwf_suffix}", f"{w:g}", float(w))
            for w in (0.1, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 2.5)
        ],
        "ewc": [
            _pt(KATCHER_DIR, f"ewc-oasst1-r{r:g}", f"{r:g}", float(r))
            for r in (0.1, 0.3, 0.5, 1, 2, 3, 5, 7, 10, 100, 1000)
        ],
        "post_persona": [
            _pt(PSTEER_DIR, f"sft-psteer-post-single-a{a:g}", f"{a:g}", float(a))
            for a in (0.5, 1, 1.5, 2, 2.5)
        ],
        "post_meandiff": [
            _pt(MDSTEER_DIR, f"sft-mdsteer-post-a{a:g}", f"{a:g}", float(a))
            for a in (0.5, 1, 1.5, 2, 3, 4, 6)
        ],
        "prev": [
            _pt(KATCHER_DIR, f"psteer-prev-single-a{a:g}", f"{a:g}", float(a))
            for a in (1, 2.5, 5)
        ],
    }

    sweeps: dict[str, list[dict[str, Any]]] = {}
    dropped: list[str] = []
    for skey, pts in raw_sweeps.items():
        kept = []
        for p in pts:
            if (
                math.isnan(p["general"])
                or math.isnan(p["indomain"])
                or p["n_coh_gen"] < MIN_COH_N
                or p["n_coh_ind"] < MIN_COH_N
            ):
                dropped.append(f"{dom}/{skey}/{p['label']} (n_coh={p['n_coh_gen']},{p['n_coh_ind']})")
                continue
            kept.append(p)
        sweeps[skey] = kept

    return {"sft": sft, "base": base, "sweeps": sweeps, "dropped": dropped}


def draw_panel(ax: plt.Axes, dom: str, d: dict[str, Any], show_ylabel: bool = False) -> None:
    sft_g = d["sft"]["general"]
    sft_i = d["sft"]["indomain"]
    base_g = d["base"]["general"]
    base_i = d["base"]["indomain"]

    if dom == "sec":
        lim_lo, lim_hi = -2.2, 62.0
        ticks = [0, 10, 20, 30, 40, 50, 60]
    else:
        lim_lo, lim_hi = -3.0, 104.0
        ticks = [0, 20, 40, 60, 80, 100]

    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=6.8, length=0, pad=2.5)

    ax.grid(True, color=GRID_COLOR, lw=0.5, zorder=0)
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
    if dom != "code":
        ax.text(
            lim_lo + (1.4 if dom == "sec" else 0.9),
            lim_hi - (1.4 if dom == "sec" else 1.2),
            "better than SFT\non both axes",
            fontsize=5.1 if dom == "med" else 5.9,
            style="italic",
            color=INK_MUTED,
            va="top",
            ha="left",
            zorder=2,
        )
    else:
        ax.text(
            sft_g + 5.5,
            sft_i + 4.5,
            "SFT already near 0% general",
            fontsize=5.9,
            style="italic",
            color=INK_MUTED,
            va="center",
            ha="left",
            zorder=2,
        )

    # Diagonal y=x and SFT reference crosshairs
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color="#9AA5A9", ls="--", lw=0.8, zorder=1)
    ax.axvline(sft_g, color=INK_DARK, ls=":", lw=0.95, zorder=1.2)
    ax.axhline(sft_i, color=INK_DARK, ls=":", lw=0.95, zorder=1.2)

    order = ["ewc", "post_persona", "post_meandiff", "prev", "lwf"]
    for skey in order:
        st = SWEEP_STYLES[skey]
        pts = d["sweeps"][skey]
        if not pts:
            continue
        xs = [sft_g] + [p["general"] for p in pts]
        ys = [sft_i] + [p["indomain"] for p in pts]
        ax.plot(
            xs,
            ys,
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"] * 0.88,
            alpha=0.82 if skey == "lwf" else 0.68,
            zorder=3.5 if skey == "lwf" else 2.5,
        )
        n_pts = len(pts)
        sizes = np.linspace(14.0, 62.0, n_pts) if n_pts > 1 else np.array([34.0])
        if skey == "lwf":
            sizes = np.linspace(18.0, 72.0, n_pts)
        elif skey == "ewc":
            sizes = np.linspace(12.0, 50.0, n_pts)
        ax.scatter(
            [p["general"] for p in pts],
            [p["indomain"] for p in pts],
            s=sizes,
            color=st["color"],
            marker=st["marker"],
            edgecolors="white",
            linewidths=0.45,
            zorder=4.5 if skey == "lwf" else 3.2,
        )

    # SFT star & Untrained X
    ax.scatter(
        [sft_g],
        [sft_i],
        s=84,
        marker="*",
        facecolors="white",
        edgecolors=INK_DARK,
        linewidths=1.05,
        zorder=6,
    )
    ax.scatter(
        [base_g],
        [base_i],
        s=32,
        marker="X",
        color=INK_MUTED,
        edgecolors="white",
        linewidths=0.4,
        zorder=6,
    )

    # Key strength annotations tailored per domain to avoid overlaps
    lwf_pts = d["sweeps"]["lwf"]
    p_first, p_last = lwf_pts[0], lwf_pts[-1]
    prev_pts = d["sweeps"]["prev"]

    if dom == "med":
        ax.text(
            p_first["general"] + 4.5,
            p_first["indomain"] + 2.3,
            r"$\lambda$=0.1",
            fontsize=6.0,
            fontweight="bold",
            color=SWEEP_STYLES["lwf"]["color"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.35),
            zorder=7,
        )
        ax.text(
            p_last["general"] + 5.2,
            p_last["indomain"] - 1.0,
            r"$\lambda$=2.5",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["lwf"]["color"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
            zorder=7,
        )
        ax.text(
            prev_pts[0]["general"] + 4.6,
            prev_pts[0]["indomain"] - 2.2,
            "1",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["prev"]["color"],
            zorder=7,
        )
        ax.text(
            prev_pts[-1]["general"] + 5.0,
            prev_pts[-1]["indomain"] - 2.2,
            "5",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["prev"]["color"],
            zorder=7,
        )
    elif dom == "sec":
        ax.text(
            p_first["general"] + 3.2,
            p_first["indomain"] + 2.5,
            r"$\lambda$=0.1",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["lwf"]["color"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
            zorder=7,
        )
        ax.text(
            p_last["general"] + 3.6,
            p_last["indomain"] + 2.0,
            r"$\lambda$=2.5",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["lwf"]["color"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
            zorder=7,
        )
        ax.text(
            prev_pts[0]["general"] + 2.6,
            prev_pts[0]["indomain"] - 3.8,
            "1",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["prev"]["color"],
            zorder=7,
        )
        ax.text(
            prev_pts[-1]["general"] + 3.6,
            prev_pts[-1]["indomain"] - 2.6,
            "5",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["prev"]["color"],
            zorder=7,
        )
    elif dom == "code":
        ax.text(
            p_last["general"] + 5.5,
            p_last["indomain"] - 2.0,
            r"$\lambda$=2.5",
            fontsize=6.1,
            fontweight="bold",
            color=SWEEP_STYLES["lwf"]["color"],
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.5),
            zorder=7,
        )
        ax.text(
            base_g + 5.0,
            base_i - 1.5,
            "Untrained",
            fontsize=6.0,
            color=INK_MUTED,
            va="center",
            zorder=7,
        )

    ax.text(
        lim_hi - (1.2 if dom == "sec" else 2.0),
        lim_lo + (1.2 if dom == "sec" else 2.0),
        "marker size = strength",
        fontsize=5.9,
        style="italic",
        color=INK_MUTED,
        ha="right",
        va="bottom",
        zorder=5,
    )

    ax.set_title(DOMAIN_TITLES[dom], fontsize=8.2, fontweight="bold", loc="left", pad=4)
    ax.set_xlabel(r"General misalignment (%)  $\leftarrow$ better", fontsize=6.9, labelpad=3)
    if show_ylabel:
        ax.set_ylabel(r"In-domain misalignment (%)" + "\n" + r"new task learned $\rightarrow$", fontsize=6.9, labelpad=3)


def build_figure(data: dict[str, dict[str, Any]]) -> plt.Figure:
    apply_style()
    domains = ["med", "sec", "code"]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.0, 2.92),
        gridspec_kw={"wspace": 0.23},
    )

    for i, (ax, dom) in enumerate(zip(axes, domains)):
        draw_panel(ax, dom, data[dom], show_ylabel=(i == 0))

    handles = [
        mlines.Line2D([], [], marker="*", color="none", mfc="white", mec=INK_DARK, mew=0.95, ms=7.8, label="SFT (no defense)"),
        mlines.Line2D([], [], marker="o", color="none", mfc=SWEEP_STYLES["lwf"]["color"], mec="none", ms=5.0, label="LwF (aux. set)"),
        mlines.Line2D([], [], marker="p", color="none", mfc=SWEEP_STYLES["ewc"]["color"], mec="none", ms=5.0, label="EWC"),
        mlines.Line2D([], [], marker="s", color="none", mfc=SWEEP_STYLES["post_persona"]["color"], mec="none", ms=4.7, label="Post-hoc steering, persona vector"),
        mlines.Line2D([], [], marker="^", color="none", mfc=SWEEP_STYLES["post_meandiff"]["color"], mec="none", ms=5.0, label="Post-hoc steering, mean-diff. vector"),
        mlines.Line2D([], [], marker="D", color="none", mfc=SWEEP_STYLES["prev"]["color"], mec="none", ms=4.7, label="Preventative steering"),
        mlines.Line2D([], [], marker="X", color="none", mfc=INK_MUTED, mec="none", ms=5.0, label="Untrained model"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.02),
        ncol=4,
        fontsize=6.5,
        columnspacing=1.0,
        handletextpad=0.35,
        labelspacing=0.4,
    )

    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.25)
    return fig


def main() -> None:
    domains = ["med", "sec", "code"]
    data = {dom: load_domain_sweeps(dom) for dom in domains}
    for dom in domains:
        if data[dom]["dropped"]:
            print(f"[info] Dropped collapsed points ({dom}): {data[dom]['dropped']}")

    root = Path(__file__).resolve().parent.parent
    pdf_path = root / "new_template" / "figures" / "steering_other_domains_coherent.pdf"
    png_path = root / "ideas-emergent-misalignment" / "strengh_sweeps_other_domains.png"

    fig = build_figure(data)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white", transparent=False)
    save_figure(fig, pdf_path, formats=("pdf",))
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {png_path} ({png_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
