#!/usr/bin/env python3
"""Generate Figure 4 / Figure 13: defenses grouped by practitioner requirements."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

from data_loader import METHOD_DISPLAY, METHOD_FAMILY, NC_DOMAINS, REQ_GROUPS
from style import (
    BAND_GRAY,
    FAMILY_COLORS,
    GRID_COLOR,
    INK_DARK,
    INK_TEXT,
    SPINE_COLOR,
    apply_style,
    save_figure,
)


def _nc_summary(methods: dict[str, Any], key: str) -> tuple[float, float, float]:
    """Return (mean_gen, mean_cond, mean_pct_of_sft_indomain) over med, legal, sec."""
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


def plot_cost_requirements(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    methods = data["methods"]
    sft_g, sft_c, _ = _nc_summary(methods, "sft")

    rows: list[dict[str, Any]] = []
    shaded_bands: list[tuple[float, float]] = []
    y = 0.0
    for grp_idx, (grp_title, is_shaded, keys) in enumerate(REQ_GROUPS):
        if grp_idx > 0:
            y += 0.35
        y_start = y
        rows.append({"kind": "header", "label": grp_title, "y": y})
        y += 1.0
        for k in keys:
            rows.append(
                {
                    "kind": "method",
                    "key": k,
                    "label": METHOD_DISPLAY[k],
                    "color": FAMILY_COLORS[METHOD_FAMILY[k]],
                    "bold": k == "lwf_aux",
                    "y": y,
                }
            )
            y += 1.0
        if is_shaded:
            shaded_bands.append((y_start - 0.5, y - 0.45))

    y_max = rows[-1]["y"]

    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(3.32, 3.45),
        sharey=True,
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.12},
    )

    for ax in (ax_l, ax_r):
        ax.set_ylim(y_max + 0.7, -0.7)
        ax.grid(axis="x", color=GRID_COLOR, lw=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.tick_params(axis="x", labelsize=7.2, length=0, pad=3)
        ax.tick_params(axis="y", length=0)
        for y0, y1 in shaded_bands:
            ax.axhspan(y0, y1, color=BAND_GRAY, zorder=0.5, lw=0)

    # Left panel: Trait misaligned (%)
    ax_l.set_xlim(-2, 66)
    ax_l.set_xticks([0, 20, 40, 60])
    ax_l.set_xlabel("Trait: misaligned (%)\n" + r"$\leftarrow$ better", fontsize=7.4, labelpad=3)
    ax_l.axvline(sft_g, color=INK_DARK, ls="--", lw=0.9, zorder=1)
    ax_l.axvline(sft_c, color=INK_DARK, ls="-.", lw=0.9, zorder=1)

    # Right panel: Task kept (% of SFT)
    ax_r.set_xlim(0, 134)
    ax_r.set_xticks([0, 50, 100])
    ax_r.set_xlabel("Task kept (% of SFT)\n" + r"better $\rightarrow$", fontsize=7.4, labelpad=3)
    ax_r.axvline(100.0, color=INK_DARK, ls=":", lw=1.0, zorder=1)

    for r in rows:
        if r["kind"] != "method":
            continue
        yc = r["y"]
        col = r["color"]
        g, c, kept = _nc_summary(methods, r["key"])
        # Left panel
        ax_l.plot([g, c], [yc, yc], color=col, lw=1.0, alpha=0.55, zorder=2)
        ax_l.scatter([g], [yc], s=18, color=col, marker="o", edgecolors="none", zorder=4)
        ax_l.scatter([c], [yc], s=18, color=col, marker="D", edgecolors="none", zorder=4)
        # Right panel lollipop
        ax_r.plot([0.0, kept], [yc, yc], color=col, lw=1.0, alpha=0.6, zorder=2)
        ax_r.scatter([kept], [yc], s=24, facecolors="white", edgecolors=col, marker="o", linewidths=1.25, zorder=5)

    # Row labels: method names right-aligned on ax_l y-ticks; group headers left-aligned
    method_rows = [r for r in rows if r["kind"] == "method"]
    ax_l.set_yticks([r["y"] for r in method_rows])
    ax_l.set_yticklabels([r["label"] for r in method_rows], fontsize=6.9)
    for lbl, r in zip(ax_l.get_yticklabels(), method_rows):
        if r["bold"]:
            lbl.set_fontweight("bold")
            lbl.set_color(INK_DARK)
        else:
            lbl.set_color(INK_TEXT)

    for r in rows:
        if r["kind"] == "header":
            ax_l.text(
                -0.89,
                r["y"],
                r["label"],
                transform=ax_l.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=7.2,
                fontweight="bold",
                color=INK_DARK,
                clip_on=False,
            )

    handles = [
        mlines.Line2D([], [], color="#777777", marker="o", ls="none", ms=4.2, label="General"),
        mlines.Line2D([], [], color="#777777", marker="D", ls="none", ms=4.0, label="Conditional"),
        mlines.Line2D([], [], color="#777777", marker="o", mfc="white", mew=1.2, ls="none", ms=4.8, label="In-domain"),
        mlines.Line2D([], [], color=INK_DARK, ls="--", lw=1.0, label="SFT"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.0),
        ncol=4,
        fontsize=6.8,
        columnspacing=0.95,
        handletextpad=0.35,
        handlelength=1.4,
    )

    fig.subplots_adjust(left=0.33, right=0.985, top=0.98, bottom=0.19)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    from data_loader import load_main_data, load_qwen35_data

    out_root = Path(__file__).resolve().parent.parent / "new_template" / "figures"
    plot_cost_requirements(load_main_data(), out_root / "cost_requirements.pdf")
    plot_cost_requirements(load_qwen35_data(), out_root / "qwen35" / "cost_requirements.pdf")
