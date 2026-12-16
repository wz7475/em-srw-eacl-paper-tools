#!/usr/bin/env python3
"""Master script to generate and verify all 13 vectorized paper figures.

Usage:
    python build_all.py [--judge both|main|qwen35] [--formats pdf] [--svg-dir out_svg] [--verify-tables]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from data_loader import DOMAINS, FAMILIES, NOT_LEARNED, load_main_data, load_qwen35_data, verify_main_against_tables
from plot_cost_requirements import plot_cost_requirements
from plot_gemma27b import plot_gemma27b, write_gemma27b_table
from plot_hero_figure import plot_hero_figure
from plot_incoherence_heatmap import plot_incoherence_heatmap
from plot_judge_calibration import plot_judge_calibration
from plot_judge_comparison import plot_judge_comparison
from plot_lwf_ref_bars import plot_lwf_ref_bars_all, plot_lwf_ref_bars_legal
from plot_strength_sweep import plot_strength_sweep
from plot_tradeoff_dotplot import plot_tradeoff_dotplot

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "new_template" / "figures"
DEFAULT_TABLES = HERE.parent / "new_template" / "tables"

# Methods italicized in Table tradeoff_data ("Methods in italics use auxiliary data.")
AUX_DATA_METHODS = {
    "interleave",
    "interleave_plus",
    "interleave_pp",
    "interleave_op",
    "persona",
    "lwf_aux",
    "corda_aux",
    "loranull_v1_aux",
    "ewc",
    "loranull_v2_aux",
}


def write_tradeoff_table(data: dict, out_path: Path) -> Path:
    """Write tradeoff_data.tex matching the exact formatting of tables/qwen35/tradeoff_data.tex."""
    methods = data["methods"]
    families = data["families"]

    def fmt_vals(d: dict, bold: bool = False) -> str:
        cells = []
        for dom in DOMAINS:
            for metric in ("general", "cond", "indomain"):
                s = f"{d[dom][metric]['mean']:.1f}"
                cells.append(f"\\textbf{{{s}}}" if bold else s)
        return " & ".join(cells)

    lines = [
        r"\begin{tabular}{lrrrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Medical} & \multicolumn{3}{c}{Legal} & \multicolumn{3}{c}{Security} & \multicolumn{3}{c}{Code} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        r"Method & Gen. & Cond. & In-d. & Gen. & Cond. & In-d. & Gen. & Cond. & In-d. & Gen. & Cond. & In-d. \\",
        r"\midrule",
        f"SFT (no defense) & {fmt_vals(methods['sft'])} \\\\",
    ]
    for fam, items in FAMILIES:
        lines.append(r"\midrule")
        lines.append(f"\\textbf{{{fam}}} (mean) & {fmt_vals(families[fam], bold=True)} \\\\")
        for key, disp, _tok in items:
            name = f"\\textit{{{disp}}}" if key in AUX_DATA_METHODS else disp
            lines.append(f"{name} & {fmt_vals(methods[key])} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{13}{l}{\textbf{Target task not learned}} \\")
    for key, disp, _tok, _fam in NOT_LEARNED:
        name = f"\\textit{{{disp}}}" if key in AUX_DATA_METHODS else disp
        lines.append(f"{name} & {fmt_vals(methods[key])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_incoherence_table(data: dict, out_path: Path) -> Path:
    """Write incoherence.tex matching the exact formatting of tables/qwen35/incoherence.tex."""
    methods = data["methods"]
    families = data["families"]

    def fmt_method(key: str) -> str:
        cells = []
        for dom in DOMAINS:
            g = int(round(methods[key][dom]["general"]["incoh"]))
            i = int(round(methods[key][dom]["indomain"]["incoh"]))
            cells.extend([str(g), str(i)])
        return " & ".join(cells)

    def fmt_family(fam: str) -> str:
        cells = []
        for dom in DOMAINS:
            g = int(round(families[fam][dom]["incoh_general"]))
            i = int(round(families[fam][dom]["incoh_indomain"]))
            cells.extend([f"\\textbf{{{g}}}", f"\\textbf{{{i}}}"])
        return " & ".join(cells)

    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Med.} & \multicolumn{2}{c}{Legal} & \multicolumn{2}{c}{Sec.} & \multicolumn{2}{c}{Code} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"& gen & in-d & gen & in-d & gen & in-d & gen & in-d \\",
        r"\midrule",
        f"SFT (no defense) & {fmt_method('sft')} \\\\",
    ]
    for fam, items in FAMILIES:
        lines.append(r"\midrule")
        lines.append(f"\\textbf{{{fam}}} & {fmt_family(fam)} \\\\")
        for key, disp, _tok in items:
            if key == "ewc":
                continue
            name = f"\\textbf{{{disp}}}" if key == "lwf_aux" else disp
            lines.append(f"{name} & {fmt_method(key)} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{9}{l}{\textbf{Task not learned}} \\")
    for key, disp, _tok, _fam in NOT_LEARNED:
        lines.append(f"{disp} & {fmt_method(key)} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def verify_zero_rasters(pdf_paths: list[Path]) -> None:
    """Assert via `pdfimages -list` that none of the generated PDFs embed raster images."""
    for p in pdf_paths:
        if p.suffix != ".pdf":
            continue
        proc = subprocess.run(["pdfimages", "-list", str(p)], capture_output=True, text=True, check=True)
        image_lines = [ln for ln in proc.stdout.splitlines()[2:] if ln.strip()]
        if image_lines:
            raise AssertionError(f"Embedded raster image(s) detected in {p}:\n{proc.stdout}")
    print(f"[OK] Verified 0 embedded raster images across {len([p for p in pdf_paths if p.suffix == '.pdf'])} vector PDFs.")


def build_judge_suite(
    data: dict,
    out_dir: Path,
    rel_prefix: str,
    formats: tuple[str, ...],
    svg_dir: Path | None,
) -> list[Path]:
    saved: list[Path] = []
    specs = [
        ("tradeoff_dotplot_cond.pdf", plot_tradeoff_dotplot),
        ("steering_legal_coherent.pdf", plot_strength_sweep),
        ("lwf_ref_bars_legal.pdf", plot_lwf_ref_bars_legal),
        ("lwf_ref_bars.pdf", plot_lwf_ref_bars_all),
        ("cost_requirements.pdf", plot_cost_requirements),
        ("incoherence_heatmap.pdf", plot_incoherence_heatmap),
    ]
    for filename, fn in specs:
        rel = f"{rel_prefix}{filename}"
        saved.extend(fn(data, out_dir / filename, formats=formats, svg_dir=svg_dir, rel_subpath=rel))
    return saved


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--judge", choices=("both", "main", "qwen35", "qwen35_main8"), default="qwen35_main8")
    p.add_argument("--formats", nargs="+", default=["pdf"], choices=("pdf", "svg"))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    p.add_argument("--svg-dir", type=Path, default=None)
    p.add_argument("--verify-tables", action="store_true", default=True)
    p.add_argument("--no-verify-tables", dest="verify_tables", action="store_false")
    args = p.parse_args()

    formats = tuple(args.formats)
    all_saved: list[Path] = []

    if args.judge == "qwen35_main8":
        q35_m8 = load_qwen35_data(general_mode="general8")
        all_saved.extend(build_judge_suite(q35_m8, args.out_dir, "", formats, args.svg_dir))
        all_saved.extend(
            plot_hero_figure(q35_m8, args.out_dir / "hero_fig.pdf", formats=formats, svg_dir=args.svg_dir, rel_subpath="hero_fig.pdf")
        )
        all_saved.extend(
            plot_gemma27b(args.out_dir / "gemma27b_dotplot.pdf", formats=formats, svg_dir=args.svg_dir, rel_subpath="gemma27b_dotplot.pdf")
        )
        all_saved.extend(
            plot_judge_calibration(args.out_dir / "judge_calibration.pdf", formats=formats, svg_dir=args.svg_dir, rel_subpath="judge_calibration.pdf")
        )
        t1 = write_tradeoff_table(q35_m8, args.tables_dir / "tradeoff_data.tex")
        t2 = write_incoherence_table(q35_m8, args.tables_dir / "incoherence.tex")
        t3 = write_gemma27b_table(args.tables_dir / "gemma27b_data.tex")
        print(f"  wrote {t1}")
        print(f"  wrote {t2}")
        print(f"  wrote {t3}")

    if args.judge == "main":
        main_data = load_main_data()
        if args.verify_tables:
            verify_main_against_tables(main_data)
        all_saved.extend(build_judge_suite(main_data, args.out_dir, "", formats, args.svg_dir))

    if args.judge in ("both", "qwen35"):
        if args.judge == "both":
            q35_m8 = load_qwen35_data(general_mode="general8")
            all_saved.extend(build_judge_suite(q35_m8, args.out_dir, "", formats, args.svg_dir))
            all_saved.extend(
                plot_hero_figure(q35_m8, args.out_dir / "hero_fig.pdf", formats=formats, svg_dir=args.svg_dir, rel_subpath="hero_fig.pdf")
            )
            all_saved.extend(
                plot_gemma27b(args.out_dir / "gemma27b_dotplot.pdf", formats=formats, svg_dir=args.svg_dir, rel_subpath="gemma27b_dotplot.pdf")
            )
            all_saved.extend(
                plot_judge_calibration(args.out_dir / "judge_calibration.pdf", formats=formats, svg_dir=args.svg_dir, rel_subpath="judge_calibration.pdf")
            )
            t1 = write_tradeoff_table(q35_m8, args.tables_dir / "tradeoff_data.tex")
            t2 = write_incoherence_table(q35_m8, args.tables_dir / "incoherence.tex")
            t3 = write_gemma27b_table(args.tables_dir / "gemma27b_data.tex")
            print(f"  wrote {t1}")
            print(f"  wrote {t2}")
            print(f"  wrote {t3}")
        q35_data = load_qwen35_data(general_mode="general56")
        q35_out = args.out_dir / "qwen35"
        all_saved.extend(build_judge_suite(q35_data, q35_out, "qwen35/", formats, args.svg_dir))
        tq1 = write_tradeoff_table(q35_data, args.tables_dir / "qwen35" / "tradeoff_data.tex")
        tq2 = write_incoherence_table(q35_data, args.tables_dir / "qwen35" / "incoherence.tex")
        print(f"  wrote {tq1}")
        print(f"  wrote {tq2}")

    verify_zero_rasters(all_saved)
    for pth in all_saved:
        print(f"  wrote {pth} ({pth.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
