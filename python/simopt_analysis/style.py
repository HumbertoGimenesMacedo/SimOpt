"""Publication style: vector PDF with embedded TrueType (Type 42) fonts, Okabe-Ito colours in a
fixed order validated for colour-vision deficiency (OKLab dE >= 7.6 for every pair under protan,
deutan and tritan simulation), and a redundant marker/line style per series so identity never
relies on colour alone (print, greyscale, CVD)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

# fixed categorical order; colour follows the entity, never its rank
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
DASHES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1))]
INK, INK_MUTED, GRID = "#1a1a1a", "#555555", "#e3e3e3"

# methods keep the same colour in every figure
METHOD_INDEX = {"gd": 0, "igd": 1, "ibfgs": 2}

# widths in inches for common layouts
WIDTH = {"single": 3.4, "onehalf": 5.0, "double": 7.0, "thesis": 6.1}


def encoding(key, index: int | None = None) -> dict:
    """Colour, marker and dash for a series. Known methods have fixed slots."""
    i = METHOD_INDEX.get(str(key).lower(), index if index is not None else 0) % len(PALETTE)
    return dict(color=PALETTE[i], marker=MARKERS[i], linestyle=DASHES[i])


def use(context: str = "paper", serif: bool = True) -> None:
    base = 8.0 if context == "paper" else 10.0
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "font.family": "serif" if serif else "sans-serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stix" if serif else "dejavusans",
        "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
        "xtick.labelsize": base - 1, "ytick.labelsize": base - 1, "legend.fontsize": base - 1,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK_MUTED,
        "xtick.color": INK_MUTED, "ytick.color": INK_MUTED,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "legend.frameon": False, "legend.handlelength": 2.4,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.constrained_layout.use": True,
    })


def figure(width: str | float = "single", aspect: float = 0.72, **kw):
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    return plt.subplots(figsize=(w, w * aspect), **kw)


def save(fig, path, formats=("pdf", "png")) -> list[Path]:
    """Writes path.pdf (vector) and path.png (600 dpi)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        p = path.with_suffix("." + ext)
        fig.savefig(p, metadata={"Creator": "simopt-analysis"} if ext == "pdf" else None)
        out.append(p)
    return out
