"""Shared publication-quality vector styling for all paper figures.

Guarantees true vector PDF/SVG output (zero rasterization, TrueType font
embedding `pdf.fonttype = 42`) calibrated to the *ACL column/text widths.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# Dark slate-teal ink matching the existing paper figure palette
INK_DARK = "#0D2B2B"
INK_TEXT = "#334145"
INK_MUTED = "#556368"
GRID_COLOR = "#DCE3E6"
SPINE_COLOR = "#B8C4C8"
BAND_GRAY = "#EDF1F2"
BAND_BLUE = "#E5EFF6"
SHADE_QUAD = "#E8EFF1"

# Defense family colors
FAMILY_COLORS = {
    "SFT": INK_DARK,
    "Data mixing": "#2CA02C",
    "Inoculation": "#9467BD",
    "Functional reg.": "#1F77B4",
    "Weight-space constr.": "#FF7F0E",
}

# Strength sweep colors & markers
SWEEP_STYLES = {
    "lwf": {"color": "#1F77B4", "marker": "o", "ls": "-", "lw": 2.2, "label": "LwF (aux. set)"},
    "ewc": {"color": "#FF7F0E", "marker": "p", "ls": (0, (2.2, 2.0)), "lw": 1.3, "label": "EWC"},
    "post_persona": {
        "color": "#8C564B",
        "marker": "s",
        "ls": "-",
        "lw": 1.3,
        "label": "Post-hoc steering,\npersona vector",
    },
    "post_meandiff": {
        "color": "#26A69A",
        "marker": "^",
        "ls": "-",
        "lw": 1.3,
        "label": "Post-hoc steering,\nmean-diff. vector",
    },
    "prev": {
        "color": "#9467BD",
        "marker": "D",
        "ls": "-",
        "lw": 1.3,
        "label": "Preventative steering",
    },
}

# Auxiliary-set bar chart colors
BAR_COLORS = {
    "general": "#2474D0",
    "indomain": "#EB612E",
    "cond": "#17A573",
}

# Domain shapes (judge comparison scatter)
DOMAIN_MARKERS = {
    "med": "o",
    "legal": "s",
    "sec": "^",
    "code": "D",
}

DOMAIN_TITLES = {
    "med": "Medical",
    "legal": "Legal",
    "sec": "Security",
    "code": "Code",
}

DOMAIN_SHORT = {
    "med": "Med.",
    "legal": "Legal",
    "sec": "Sec.",
    "code": "Code",
}


def apply_style() -> None:
    """Configure Matplotlib rcParams for crisp infinite-zoom vector output."""
    mpl.rcParams.update(
        {
            # True vector fonts (no Type 3 bitmaps; selectable text in PDF/SVG)
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            # Clean sans-serif matching original figures
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            # Crisp axes & grids
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.75,
            "axes.labelcolor": INK_DARK,
            "axes.titlecolor": INK_DARK,
            "xtick.color": INK_TEXT,
            "ytick.color": INK_TEXT,
            "text.color": INK_DARK,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.55,
            "axes.axisbelow": True,
            # Clean legend defaults
            "legend.frameon": False,
            # Never rasterize vector primitives
            "path.simplify": False,
        }
    )


def save_figure(
    fig: plt.Figure,
    out_path: Path,
    formats: tuple[str, ...] = ("pdf",),
    svg_dir: Path | None = None,
    rel_subpath: str | None = None,
) -> list[Path]:
    """Save figure in vector format(s) with tight bounding box and zero rasterization."""
    saved: list[Path] = []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        if fmt == "svg" and svg_dir is not None and rel_subpath is not None:
            target = svg_dir / Path(rel_subpath).with_suffix(".svg")
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            target = out_path.with_suffix(f".{fmt}")
        fig.savefig(
            target,
            format=fmt,
            bbox_inches="tight",
            pad_inches=0.04,
            facecolor="white",
            transparent=False,
        )
        saved.append(target)
    plt.close(fig)
    return saved
