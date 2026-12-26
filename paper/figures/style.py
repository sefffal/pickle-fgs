"""Shared look of the paper's figures.

    from style import *          # in a script inside paper/figures/
    fig, ax = plt.subplots(figsize=(COL, 2.6))
    ...
    save(fig, "fringe_single")   # figures/pdf/fringe_single.pdf

Colour follows the entity, everywhere in the paper:
    TARGET (blue, star marker), REF (aqua, circle), BAD (red, cross: wrong lock or rejected),
    XAX (violet) and YAX (orange) for the two detector axes, GAIA (ink) for Gaia's prediction.
Text is always ink or grey, never the colour of a series.
"""

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]

COL, WIDE = 3.4, 7.1  #: widths of one column and of the page [inch]

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e6e5df", "#a9a89f"
BLUE, AQUA, YELLOW, GREEN, VIOLET, RED, MAGENTA, ORANGE = (
    "#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834")
TARGET, REF, BAD, XAX, YAX, GAIA = BLUE, AQUA, RED, VIOLET, ORANGE, INK
LIGHT = dict(target="#cfe1f7", ref="#c9ecdf", bad="#f8d3d2", x="#d8d3ee", y="#fadacd")  #: pale fills
#: one hue for magnitudes; blue - grey - red for signed values
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#8db8ea", "#2a78d6", "#123f78"])
DIV = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#1c5cab", "#8db8ea", "#efeeea", "#f0a09f", "#b32c2b"])

matplotlib.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "figure.constrained_layout.use": True,
})


def note(ax, text, xy, xytext, **kw):
    """A short label with a thin leader line."""
    kw = {"fontsize": 7, "color": INK2, "ha": "left", "va": "center",
          "arrowprops": dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2), **kw}
    return ax.annotate(text, xy, xytext, **kw)


def save(fig, name):
    """Write figures/pdf/<name>.pdf, and a PNG to look at in $FIG_PREVIEW if that is set."""
    fig.savefig(HERE / "pdf" / f"{name}.pdf")
    if os.environ.get("FIG_PREVIEW"):
        fig.savefig(Path(os.environ["FIG_PREVIEW"]) / f"{name}.png", dpi=200)
    plt.close(fig)
