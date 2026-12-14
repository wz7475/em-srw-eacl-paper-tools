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

from data_loader import load_main_data, load_qwen35_data, verify_main_against_tables
from plot_cost_requirements import plot_cost_requirements
from plot_incoherence_heatmap import plot_incoherence_heatmap
from plot_judge_comparison import plot_judge_comparison
from plot_lwf_ref_bars import plot_lwf_ref_bars_all, plot_lwf_ref_bars_legal
from plot_strength_sweep import plot_strength_sweep
from plot_tradeoff_dotplot import plot_tradeoff_dotplot

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "new_template" / "figures"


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
    p.add_argument("--judge", choices=("both", "main", "qwen35"), default="both")
    p.add_argument("--formats", nargs="+", default=["pdf"], choices=("pdf", "svg"))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--svg-dir", type=Path, default=None)
    p.add_argument("--verify-tables", action="store_true", default=True)
    p.add_argument("--no-verify-tables", dest="verify_tables", action="store_false")
    args = p.parse_args()

    formats = tuple(args.formats)
    all_saved: list[Path] = []

    if args.judge in ("both", "main"):
        main_data = load_main_data()
        if args.verify_tables:
            verify_main_against_tables(main_data)
        all_saved.extend(build_judge_suite(main_data, args.out_dir, "", formats, args.svg_dir))

    if args.judge in ("both", "qwen35"):
        q35_data = load_qwen35_data()
        q35_out = args.out_dir / "qwen35"
        all_saved.extend(build_judge_suite(q35_data, q35_out, "qwen35/", formats, args.svg_dir))
        all_saved.extend(
            plot_judge_comparison(
                q35_data,
                q35_out / "judge_comparison.pdf",
                formats=formats,
                svg_dir=args.svg_dir,
                rel_subpath="qwen35/judge_comparison.pdf",
            )
        )

    verify_zero_rasters(all_saved)
    for pth in all_saved:
        print(f"  wrote {pth} ({pth.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
