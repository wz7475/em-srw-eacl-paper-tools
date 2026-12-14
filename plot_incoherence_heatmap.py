#!/usr/bin/env python3
"""Generate Figure 5 / Figure 9: 100% vector incoherence heatmap (no raster imshow)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from data_loader import DOMAINS, FAMILIES, HEATMAP_SHORT_NAMES, NOT_LEARNED
from style import (
    DOMAIN_SHORT,
    FAMILY_COLORS,
    INK_DARK,
    INK_MUTED,
    INK_TEXT,
    apply_style,
    save_figure,
)


def _make_cmaps() -> tuple[mcolors.LinearSegmentedColormap, mcolors.LinearSegmentedColormap]:
    # Warm cream -> amber -> rust (matching Figure 5 general scale 0..40)
    cmap_gen = mcolors.LinearSegmentedColormap.from_list(
        "incoh_gen",
        ["#FFFFFF", "#FDF7EC", "#F6D59D", "#E89B4C", "#C84B1D", "#9B1D0B"],
    )
    # White -> cool slate gray (matching Figure 5 in-domain scale 0..80)
    cmap_ind = mcolors.LinearSegmentedColormap.from_list(
        "incoh_ind",
        ["#FFFFFF", "#E3E8EA", "#B8C3C7", "#8B979B", "#5C686C", "#333D40"],
    )
    return cmap_gen, cmap_ind


def _draw_vector_colorbar(
    ax: plt.Axes,
    x0: float,
    y0: float,
    width: float,
    height: float,
    cmap: mcolors.Colormap,
    vmin: float,
    vmax: float,
    ticks: list[tuple[float, str]],
    title: str,
    n_steps: int = 128,
) -> None:
    """Draw a seamless colorbar using pure vector rectangles (zero rasterization)."""
    step_w = width / n_steps
    for i in range(n_steps):
        val = (i + 0.5) / n_steps
        ax.add_patch(
            mpatches.Rectangle(
                (x0 + i * step_w, y0),
                step_w + 0.002,  # tiny overlap avoids PDF anti-aliasing hairline seams
                height,
                facecolor=cmap(val),
                edgecolor="none",
                zorder=2,
            )
        )
    y_bot = y0 + height
    for tval, tlbl in ticks:
        frac = (tval - vmin) / (vmax - vmin)
        tx = x0 + frac * width
        ax.plot([tx, tx], [y_bot, y_bot + 0.16], color=INK_TEXT, lw=0.65, zorder=3)
        ax.text(tx, y_bot + 0.24, tlbl, ha="center", va="top", fontsize=6.4, color=INK_TEXT)
    ax.text(x0 + width / 2.0, y_bot + 0.92, title, ha="center", va="top", fontsize=7.2, color=INK_DARK)


def plot_incoherence_heatmap(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    methods = data["methods"]
    families = data["families"]
    cmap_gen, cmap_ind = _make_cmaps()

    # Build rows (excluding EWC, matching Table 2 & Figure 5)
    rows: list[dict[str, Any]] = [
        {"kind": "sft", "key": "sft", "label": "SFT (no defense)", "bold": True, "label_color": INK_DARK},
        {"kind": "gap"},
    ]
    for fam, items in FAMILIES:
        fam_label = "Wt.-space constr." if fam == "Weight-space constr." else fam
        rows.append(
            {
                "kind": "family",
                "fam": fam,
                "label": fam_label,
                "bold": True,
                "label_color": FAMILY_COLORS[fam],
            }
        )
        for key, _disp, _tok in items:
            if key == "ewc":
                continue
            rows.append(
                {
                    "kind": "method",
                    "key": key,
                    "label": HEATMAP_SHORT_NAMES[key],
                    "bold": key == "lwf_aux",
                    "label_color": INK_DARK if key == "lwf_aux" else INK_TEXT,
                    "bar_color": FAMILY_COLORS[fam],
                    "outline": key == "lwf_aux",
                }
            )
    rows.append({"kind": "header", "label": "Task not learned", "bold": True, "label_color": INK_MUTED})
    for key, _disp, _tok, fam in NOT_LEARNED:
        rows.append(
            {
                "kind": "method",
                "key": key,
                "label": HEATMAP_SHORT_NAMES[key],
                "bold": False,
                "label_color": INK_TEXT,
                "bar_color": FAMILY_COLORS[fam],
                "outline": False,
            }
        )

    # Coordinate geometry in data units
    cell_w = 1.0
    cell_h = 0.88
    intra_gap = 0.08
    dom_gap = 0.30
    x_cols: list[tuple[float, float]] = []
    cx = 0.0
    for _dom in DOMAINS:
        x_g = cx
        x_i = cx + cell_w + intra_gap
        x_cols.append((x_g, x_i))
        cx = x_i + cell_w + dom_gap
    total_w = cx - dom_gap

    y_pos: list[float] = []
    cy = 0.0
    for r in rows:
        y_pos.append(cy)
        cy += 0.42 if r["kind"] == "gap" else 1.0
    total_h = cy

    fig, ax = plt.subplots(figsize=(3.32, 4.82))
    ax.set_xlim(-3.85, total_w + 0.15)
    ax.set_ylim(total_h + 3.9, -1.85)
    ax.axis("off")

    # Domain & subcolumn headers
    for dom, (x_g, x_i) in zip(DOMAINS, x_cols):
        dom_mid = (x_g + x_i + cell_w) / 2.0
        ax.text(dom_mid, -1.28, DOMAIN_SHORT[dom], ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK_DARK)
        ax.text(x_g + cell_w / 2.0, -0.58, "gen", ha="center", va="center", fontsize=6.4, color=INK_TEXT)
        ax.text(x_i + cell_w / 2.0, -0.58, "in-d", ha="center", va="center", fontsize=6.4, color=INK_TEXT)

    # Draw rows
    for r, yc in zip(rows, y_pos):
        kind = r["kind"]
        if kind == "gap":
            continue

        # Row label on left
        ax.text(
            -0.55,
            yc + cell_h / 2.0,
            r["label"],
            ha="right",
            va="center",
            fontsize=6.9,
            fontweight="bold" if r["bold"] else "normal",
            color=r["label_color"],
        )

        if kind == "header":
            continue

        # Family color indicator bar for individual methods
        if kind == "method" and "bar_color" in r:
            ax.add_patch(
                mpatches.Rectangle(
                    (-0.42, yc + 0.03),
                    0.20,
                    cell_h - 0.06,
                    facecolor=r["bar_color"],
                    edgecolor="none",
                    zorder=2,
                )
            )

        # Draw 8 vector cells
        for dom, (x_g, x_i) in zip(DOMAINS, x_cols):
            if kind == "family":
                vg = families[r["fam"]][dom]["incoh_general"]
                vi = families[r["fam"]][dom]["incoh_indomain"]
            else:
                vg = methods[r["key"]][dom]["general"]["incoh"]
                vi = methods[r["key"]][dom]["indomain"]["incoh"]

            ig = int(round(vg))
            ii = int(round(vi))

            cg = cmap_gen(np.clip(vg / 40.0, 0.0, 1.0))
            ci = cmap_ind(np.clip(vi / 80.0, 0.0, 1.0))

            ax.add_patch(mpatches.Rectangle((x_g, yc), cell_w, cell_h, facecolor=cg, edgecolor="none", zorder=2))
            ax.add_patch(mpatches.Rectangle((x_i, yc), cell_w, cell_h, facecolor=ci, edgecolor="none", zorder=2))

            tg_col = "white" if vg >= 24 else INK_DARK
            ti_col = "white" if vi >= 46 else INK_DARK
            fw = "bold" if kind in ("sft", "family") else "normal"

            ax.text(x_g + cell_w / 2.0, yc + cell_h / 2.0, f"{ig}", ha="center", va="center", fontsize=6.7, fontweight=fw, color=tg_col, zorder=3)
            ax.text(x_i + cell_w / 2.0, yc + cell_h / 2.0, f"{ii}", ha="center", va="center", fontsize=6.7, fontweight=fw, color=ti_col, zorder=3)

        # Blue outline box around LwF (aux)
        if r.get("outline"):
            ax.add_patch(
                mpatches.Rectangle(
                    (-0.06, yc - 0.05),
                    total_w + 0.12,
                    cell_h + 0.10,
                    facecolor="none",
                    edgecolor=FAMILY_COLORS["Functional reg."],
                    linewidth=1.35,
                    zorder=5,
                )
            )

    # Bottom dual vector colorbars
    cb_y = total_h + 1.55
    cb_h = 0.45
    cb_w = (total_w - 0.55) / 2.0
    ax.text(total_w / 2.0, cb_y - 0.65, "Incoherent responses (%)", ha="center", va="center", fontsize=7.6, fontweight="bold", color=INK_DARK)
    _draw_vector_colorbar(
        ax,
        0.0,
        cb_y,
        cb_w,
        cb_h,
        cmap_gen,
        0.0,
        40.0,
        [(0, "0"), (10, "10"), (20, "20"), (30, "30"), (40, "≥40")],
        "General",
    )
    _draw_vector_colorbar(
        ax,
        cb_w + 0.55,
        cb_y,
        cb_w,
        cb_h,
        cmap_ind,
        0.0,
        80.0,
        [(0, "0"), (20, "20"), (40, "40"), (60, "60"), (80, "≥80")],
        "In-domain",
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    from data_loader import load_main_data, load_qwen35_data

    out_root = Path(__file__).resolve().parent.parent / "new_template" / "figures"
    plot_incoherence_heatmap(load_main_data(), out_root / "incoherence_heatmap.pdf")
    plot_incoherence_heatmap(load_qwen35_data(), out_root / "qwen35" / "incoherence_heatmap.pdf")
