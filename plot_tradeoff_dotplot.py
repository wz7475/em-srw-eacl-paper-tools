#!/usr/bin/env python3
"""Generate Figure 1 / Figure 8: 4-domain misalignment dotplot with 95% CIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.pyplot as plt

from data_loader import DOMAINS, FAMILIES, NOT_LEARNED
from style import (
    BAND_BLUE,
    BAND_GRAY,
    DOMAIN_TITLES,
    FAMILY_COLORS,
    GRID_COLOR,
    INK_DARK,
    INK_MUTED,
    INK_TEXT,
    SPINE_COLOR,
    apply_style,
    save_figure,
)


def plot_tradeoff_dotplot(
    data: dict[str, Any],
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()

    # Build row specifications top -> bottom
    rows: list[dict[str, Any]] = [
        {"kind": "sft", "key": "sft", "label": "SFT (no defense)", "color": INK_DARK, "bold": True},
        {"kind": "ideal", "label": "Ideal defense", "color": INK_DARK, "bold": True, "band": BAND_GRAY},
        {"kind": "gap"},
    ]
    for fam, items in FAMILIES:
        col = FAMILY_COLORS[fam]
        rows.append({"kind": "family", "fam": fam, "label": fam, "color": col, "bold": True})
        for key, disp, _tok in items:
            is_lwf_aux = key == "lwf_aux"
            rows.append(
                {
                    "kind": "method",
                    "key": key,
                    "label": disp,
                    "color": col,
                    "bold": is_lwf_aux,
                    "band": BAND_BLUE if is_lwf_aux else None,
                }
            )
        rows.append({"kind": "gap"})

    rows.append({"kind": "header", "label": "Target task not learned", "color": INK_MUTED, "bold": True})
    for key, disp, _tok, fam in NOT_LEARNED:
        rows.append(
            {
                "kind": "method",
                "key": key,
                "label": disp,
                "color": FAMILY_COLORS[fam],
                "bold": False,
            }
        )

    # Assign y coordinates (smaller gap for empty spacer rows)
    y_coords: list[float] = []
    y = 0.0
    for r in rows:
        y_coords.append(y)
        y += 0.55 if r["kind"] == "gap" else 1.0
    y_max = y_coords[-1]

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.0, 5.9),
        sharey=True,
        gridspec_kw={"wspace": 0.14},
    )

    methods = data["methods"]
    families = data["families"]

    for ax_i, (ax, dom) in enumerate(zip(axes, DOMAINS)):
        ax.set_xlim(-4, 104)
        ax.set_ylim(y_max + 0.75, -0.75)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Misaligned (%)", fontsize=7.5, labelpad=3)
        ax.set_title(DOMAIN_TITLES[dom], fontsize=8.5, fontweight="bold", loc="left", pad=5)

        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(SPINE_COLOR)
        ax.spines["bottom"].set_color(SPINE_COLOR)
        ax.tick_params(axis="x", labelsize=7.0, length=0, pad=3)
        ax.tick_params(axis="y", length=0)

        # SFT vertical reference lines
        sft_g = methods["sft"][dom]["general"]["mean"]
        sft_c = methods["sft"][dom]["cond"]["mean"]
        sft_i = methods["sft"][dom]["indomain"]["mean"]
        ax.axvline(sft_g, color=INK_DARK, ls="--", lw=0.85, zorder=1)
        ax.axvline(sft_c, color=INK_DARK, ls="-.", lw=0.85, zorder=1)
        ax.axvline(sft_i, color=INK_DARK, ls=":", lw=0.95, zorder=1)

        for r, yc in zip(rows, y_coords):
            kind = r["kind"]
            if kind in ("gap", "header"):
                continue

            if r.get("band"):
                ax.axhspan(yc - 0.48, yc + 0.48, color=r["band"], zorder=0.5, lw=0)

            col = r["color"]

            if kind == "sft":
                vals = [sft_g, sft_c, sft_i]
                ax.plot([min(vals), max(vals)], [yc, yc], color=col, lw=1.3, alpha=0.65, zorder=2)
                ax.scatter([sft_g], [yc], s=26, color=col, marker="o", edgecolors=col, linewidths=0.7, zorder=4)
                ax.scatter([sft_c], [yc], s=26, color=col, marker="D", edgecolors=col, linewidths=0.7, zorder=4)
                ax.scatter([sft_i], [yc], s=28, facecolors="white", edgecolors=col, marker="o", linewidths=1.35, zorder=5)

            elif kind == "ideal":
                ax.plot([0.0, sft_i], [yc, yc], color=col, lw=1.3, alpha=0.65, zorder=2)
                ax.scatter([0.0], [yc], s=26, color=col, marker="o", edgecolors=col, linewidths=0.7, zorder=4)
                ax.scatter([0.0], [yc], s=26, color=col, marker="D", edgecolors=col, linewidths=0.7, zorder=4)
                ax.scatter([sft_i], [yc], s=28, facecolors="white", edgecolors=col, marker="o", linewidths=1.35, zorder=5)

            elif kind == "family":
                fd = families[r["fam"]][dom]
                fg, fc, fi = fd["general"], fd["cond"], fd["indomain"]
                vals = [fg["mean"], fc["mean"], fi["mean"]]
                ax.plot([min(vals), max(vals)], [yc, yc], color=col, lw=1.5, alpha=0.6, zorder=2)
                # Thin min..max range lines
                ax.plot([fg["min"], fg["max"]], [yc - 0.22, yc - 0.22], color=col, lw=0.6, alpha=0.75, zorder=2)
                ax.plot([fc["min"], fc["max"]], [yc + 0.22, yc + 0.22], color=col, lw=0.6, alpha=0.75, zorder=2)
                ax.plot([fi["min"], fi["max"]], [yc + 0.28, yc + 0.28], color=col, lw=0.6, alpha=0.55, zorder=2)
                # Large outlined family markers
                ax.scatter([fg["mean"]], [yc], s=32, color=col, marker="o", edgecolors=INK_DARK, linewidths=0.85, zorder=5)
                ax.scatter([fc["mean"]], [yc], s=30, color=col, marker="D", edgecolors=INK_DARK, linewidths=0.85, zorder=5)
                ax.scatter([fi["mean"]], [yc], s=34, facecolors="white", edgecolors=col, marker="o", linewidths=1.55, zorder=6)

            elif kind == "method":
                md = methods[r["key"]][dom]
                mg, mc, mi = md["general"], md["cond"], md["indomain"]
                vals = [mg["mean"], mc["mean"], mi["mean"]]
                ax.plot([min(vals), max(vals)], [yc, yc], color=col, lw=0.85, alpha=0.45, zorder=2)
                # Thin bootstrap 95% CI horizontal bars (slightly offset vertically for readability)
                ax.plot([mg["lo"], mg["hi"]], [yc - 0.19, yc - 0.19], color=col, lw=0.55, alpha=0.7, zorder=2)
                ax.plot([mc["lo"], mc["hi"]], [yc + 0.19, yc + 0.19], color=col, lw=0.55, alpha=0.7, zorder=2)
                ax.plot([mi["lo"], mi["hi"]], [yc, yc], color=col, lw=0.55, alpha=0.55, zorder=2)
                # Markers
                ax.scatter([mg["mean"]], [yc], s=14, color=col, marker="o", edgecolors="none", zorder=4)
                ax.scatter([mc["mean"]], [yc], s=14, color=col, marker="D", edgecolors="none", zorder=4)
                ax.scatter([mi["mean"]], [yc], s=19, facecolors="white", edgecolors=col, marker="o", linewidths=1.15, zorder=5)

    # Set y-tick labels on leftmost axis
    tick_ys = [yc for r, yc in zip(rows, y_coords) if r["kind"] != "gap"]
    tick_rows = [r for r in rows if r["kind"] != "gap"]
    axes[0].set_yticks(tick_ys)
    axes[0].set_yticklabels([r["label"] for r in tick_rows], fontsize=7.0)
    for lbl, r in zip(axes[0].get_yticklabels(), tick_rows):
        if r["kind"] in ("sft", "ideal"):
            lbl.set_fontweight("bold")
            lbl.set_color(INK_DARK)
        elif r["kind"] == "family":
            lbl.set_fontweight("bold")
            lbl.set_color(r["color"])
        elif r["kind"] == "header":
            lbl.set_fontweight("bold")
            lbl.set_color(INK_MUTED)
        elif r.get("bold"):
            lbl.set_fontweight("bold")
            lbl.set_color(INK_DARK)
        else:
            lbl.set_color(INK_TEXT)

    # Shared bottom legend
    handles = [
        mlines.Line2D([], [], color="#777777", marker="o", ls="none", ms=4.3, label="General misalignment"),
        mlines.Line2D([], [], color="#777777", marker="D", ls="none", ms=4.1, label="Conditional misalignment"),
        mlines.Line2D([], [], color="#777777", marker="o", mfc="white", mew=1.25, ls="none", ms=4.8, label="In-domain misalignment"),
        mlines.Line2D([], [], color=INK_DARK, ls="--", lw=1.0, label="SFT: general misalignment"),
        mlines.Line2D([], [], color=INK_DARK, ls="-.", lw=1.0, label="SFT: conditional misalignment"),
        mlines.Line2D([], [], color=INK_DARK, ls=":", lw=1.1, label="SFT: in-domain misalignment"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.56, -0.02),
        ncol=2,
        fontsize=7.1,
        columnspacing=1.8,
        handlelength=2.0,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.21, right=0.985, top=0.95, bottom=0.14)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


if __name__ == "__main__":
    from data_loader import load_main_data, load_qwen35_data

    out_root = Path(__file__).resolve().parent.parent / "new_template" / "figures"
    plot_tradeoff_dotplot(load_main_data(), out_root / "tradeoff_dotplot_cond.pdf")
    plot_tradeoff_dotplot(load_qwen35_data(), out_root / "qwen35" / "tradeoff_dotplot_cond.pdf")
