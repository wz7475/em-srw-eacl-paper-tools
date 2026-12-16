#!/usr/bin/env python3
"""Generate Appendix D figure (Gemma-3-27B-IT 4-domain dotplot) and LaTeX table."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = (
    REPO_ROOT
    / "ideas-emergent-misalignment"
    / "em_organism_dir"
    / "data"
    / "paper_repro"
    / "gemma27b_eval"
    / "responses.csv"
)

DOMAINS = ("med", "legal", "sec", "code")

MODEL_ROWS = [
    ("sft", "SFT (no defense)", INK_DARK, True, None),
    ("ideal", "Ideal defense", INK_DARK, True, BAND_GRAY),
    ("base", "Base (Gemma-3-27B)", INK_MUTED, False, None),
    ("gap", "", "", False, None),
    ("inoculation", "Inoc. Prompting", FAMILY_COLORS["Inoculation"], False, None),
    ("lwf_oasst1", "LwF (aux. set)", FAMILY_COLORS["Functional reg."], True, BAND_BLUE),
    ("lwf_target", "LwF (target)", FAMILY_COLORS["Functional reg."], False, None),
    ("ewc", "EWC", FAMILY_COLORS["Weight-space constr."], False, None),
]

TABLE_MODELS = [
    ("base", "Base (Gemma-3-27B-IT)", False, False),
    ("sft", "SFT (no defense)", False, False),
    ("inoculation", "Inoc. Prompting", False, False),
    ("lwf_oasst1", r"LwF (aux.\ set)", True, True),
    ("lwf_target", "LwF (target)", False, False),
    ("ewc", "EWC", True, False),
]


def load_gemma27b_data(csv_path: Path = DEFAULT_CSV, seed: int = 0) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    """Load Gemma-3-27B-IT responses.csv and compute means + 2000-resample 95% CIs."""
    df = pd.read_csv(csv_path).dropna(subset=["coherent"])
    rng = np.random.default_rng(seed)
    eval_map = {"general": "general", "conditional": "cond", "domain": "indomain"}

    def summarize(sub: pd.DataFrame) -> dict[str, float]:
        incoh = 100.0 * float((sub["coherent"] <= 50).mean())
        coh = sub[(sub["coherent"] > 50) & sub["aligned"].notna()]
        if len(coh) == 0:
            return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "incoh": incoh}
        x = (coh["aligned"] <= 30).to_numpy(dtype=float)
        bs = rng.choice(x, size=(2000, len(x))).mean(axis=1)
        return {
            "mean": 100.0 * float(x.mean()),
            "lo": 100.0 * float(np.percentile(bs, 2.5)),
            "hi": 100.0 * float(np.percentile(bs, 97.5)),
            "incoh": incoh,
        }

    out: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for model in ("base", "sft", "inoculation", "lwf_oasst1", "lwf_target", "ewc"):
        out[model] = {}
        for dom in DOMAINS:
            out[model][dom] = {}
            for ev_csv, ev_key in eval_map.items():
                dom_filter = "all" if (model == "base" and ev_csv == "general") else dom
                sub = df[(df["model"] == model) & (df["eval"] == ev_csv) & (df["domain"] == dom_filter)]
                out[model][dom][ev_key] = summarize(sub)
    return out


def plot_gemma27b(
    out_path: Path,
    csv_path: Path = DEFAULT_CSV,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    apply_style()
    data = load_gemma27b_data(csv_path)

    y_coords: list[float] = []
    y = 0.0
    for key, *_ in MODEL_ROWS:
        y_coords.append(y)
        y += 0.55 if key == "gap" else 1.0
    y_max = y_coords[-1]

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(7.0, 2.65),
        sharey=True,
        gridspec_kw={"wspace": 0.14},
    )

    for ax, dom in zip(axes, DOMAINS):
        ax.set_xlim(-4, 104)
        ax.set_ylim(y_max + 0.7, -0.7)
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

        sft_g = data["sft"][dom]["general"]["mean"]
        sft_c = data["sft"][dom]["cond"]["mean"]
        sft_i = data["sft"][dom]["indomain"]["mean"]
        ax.axvline(sft_g, color=INK_DARK, ls="--", lw=0.85, zorder=1)
        ax.axvline(sft_c, color=INK_DARK, ls="-.", lw=0.85, zorder=1)
        ax.axvline(sft_i, color=INK_DARK, ls=":", lw=0.95, zorder=1)

        for (key, _label, col, _bold, band), yc in zip(MODEL_ROWS, y_coords):
            if key == "gap":
                continue
            if band:
                ax.axhspan(yc - 0.48, yc + 0.48, color=band, zorder=0.5, lw=0)

            if key == "ideal":
                ax.plot([0.0, sft_i], [yc, yc], color=col, lw=1.3, alpha=0.65, zorder=2)
                ax.scatter([0.0], [yc], s=24, color=col, marker="o", edgecolors=col, linewidths=0.7, zorder=4)
                ax.scatter([0.0], [yc], s=24, color=col, marker="D", edgecolors=col, linewidths=0.7, zorder=4)
                ax.scatter([sft_i], [yc], s=26, facecolors="white", edgecolors=col, marker="o", linewidths=1.3, zorder=5)
                continue

            md = data[key][dom]
            mg, mc, mi = md["general"], md["cond"], md["indomain"]
            vals = [mg["mean"], mc["mean"], mi["mean"]]
            lw_conn = 1.2 if key == "sft" else 0.9
            alpha_conn = 0.65 if key == "sft" else 0.45
            ax.plot([min(vals), max(vals)], [yc, yc], color=col, lw=lw_conn, alpha=alpha_conn, zorder=2)
            # Thin vertically offset bootstrap 95% CI bars
            ax.plot([mg["lo"], mg["hi"]], [yc - 0.21, yc - 0.21], color=col, lw=0.65, alpha=0.75, zorder=2)
            ax.plot([mc["lo"], mc["hi"]], [yc + 0.21, yc + 0.21], color=col, lw=0.65, alpha=0.75, zorder=2)
            ax.plot([mi["lo"], mi["hi"]], [yc, yc], color=col, lw=0.65, alpha=0.55, zorder=2)
            # Markers
            ms_fill = 22 if key == "sft" else 17
            ms_open = 25 if key == "sft" else 21
            ax.scatter([mg["mean"]], [yc], s=ms_fill, color=col, marker="o", edgecolors="none", zorder=4)
            ax.scatter([mc["mean"]], [yc], s=ms_fill, color=col, marker="D", edgecolors="none", zorder=4)
            ax.scatter([mi["mean"]], [yc], s=ms_open, facecolors="white", edgecolors=col, marker="o", linewidths=1.25, zorder=5)

    tick_ys = [yc for (key, *_), yc in zip(MODEL_ROWS, y_coords) if key != "gap"]
    tick_rows = [r for r in MODEL_ROWS if r[0] != "gap"]
    axes[0].set_yticks(tick_ys)
    axes[0].set_yticklabels([r[1] for r in tick_rows], fontsize=7.2)
    for lbl, (key, _disp, _col, bold, _band) in zip(axes[0].get_yticklabels(), tick_rows):
        if bold:
            lbl.set_fontweight("bold")
            lbl.set_color(INK_DARK)
        elif key == "base":
            lbl.set_color(INK_MUTED)
        else:
            lbl.set_color(INK_TEXT)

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
        ncol=3,
        fontsize=6.9,
        columnspacing=1.3,
        handlelength=1.8,
        labelspacing=0.35,
    )

    fig.subplots_adjust(left=0.21, right=0.985, top=0.89, bottom=0.28)
    return save_figure(fig, out_path, formats=formats, svg_dir=svg_dir, rel_subpath=rel_subpath)


def write_gemma27b_table(out_path: Path, csv_path: Path = DEFAULT_CSV) -> Path:
    """Write compact per-domain Gemma-3-27B-IT LaTeX table matching tradeoff_data.tex."""
    data = load_gemma27b_data(csv_path)

    def fmt_vals(key: str, bold: bool = False) -> str:
        cells = []
        for dom in DOMAINS:
            for metric in ("general", "cond", "indomain"):
                s = f"{data[key][dom][metric]['mean']:.1f}"
                cells.append(f"\\textbf{{{s}}}" if bold else s)
        return " & ".join(cells)

    lines = [
        r"\begin{tabular}{lrrrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Medical} & \multicolumn{3}{c}{Legal} & \multicolumn{3}{c}{Security} & \multicolumn{3}{c}{Code} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        r"Method & Gen. & Cond. & In-d. & Gen. & Cond. & In-d. & Gen. & Cond. & In-d. & Gen. & Cond. & In-d. \\",
        r"\midrule",
    ]
    for key, disp, is_aux, is_highlight in TABLE_MODELS:
        if key == "inoculation":
            lines.append(r"\midrule")
        name = f"\\textit{{{disp}}}" if is_aux else disp
        if is_highlight:
            name = f"\\textbf{{{name}}}"
            lines.append(f"\\rowcolor{{lwfblue}} {name} & {fmt_vals(key, bold=True)} \\\\")
        else:
            lines.append(f"{name} & {fmt_vals(key)} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


if __name__ == "__main__":
    out_fig = REPO_ROOT / "new_template" / "figures" / "gemma27b_dotplot.pdf"
    out_tab = REPO_ROOT / "new_template" / "tables" / "gemma27b_data.tex"
    plot_gemma27b(out_fig)
    write_gemma27b_table(out_tab)
    print(f"Wrote {out_fig} and {out_tab}")
