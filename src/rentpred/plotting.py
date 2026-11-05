"""One chart style for every figure in the project (light surface, hairline grid, thin marks)."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # scripts render off-screen; notebooks keep inline plots
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

BLUE = "#2a78d6"  # categorical slot 1 / sequential default
ORANGE = "#eb6834"  # slot 2
AQUA = "#1baf7a"  # slot 3
BLUE_LIGHT = "#86b6ef"  # sequential step 250, for de-emphasised marks
RED = "#e34948"  # diverging pole

SEQUENTIAL = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _sans() -> list[str]:
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans"]
    return [f for f in preferred if f in available] + ["DejaVu Sans"]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": _sans(),
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 24,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def subtitle(ax, text: str) -> None:
    """Secondary line under the title, in secondary ink."""
    ax.text(0, 1.012, text, transform=ax.transAxes, color=INK_2, fontsize=9, va="bottom")


def rounded_hbars(
    ax, labels, values, color=BLUE, colors=None, height=0.56, radius_px=4.0, xlim=None
):
    """Horizontal bars growing from x=0 with a 4px rounded data end and a square baseline.

    Negative values grow to the left. Pass `xlim` to fix the axis before the bars are drawn
    (the rounding is computed in pixels, so later limit changes distort it slightly).
    """
    n = len(values)
    colors = colors or [color] * n
    vmax = max(max(values), 0) if n else 1
    vmin = min(min(values), 0) if n else 0
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(xlim or (vmin * 1.12, vmax * 1.12))
    ax.set_yticks(range(n), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    fig = ax.figure
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    px_per_x = bbox.width / (x1 - x0)
    px_per_y = bbox.height / abs(y1 - y0)
    r = radius_px / px_per_x
    aspect = px_per_x / px_per_y
    for i, (v, c) in enumerate(zip(values, colors, strict=True)):
        width = abs(v)
        if width == 0:
            continue
        left = min(v, 0)
        ax.add_patch(
            FancyBboxPatch(
                (left, i - height / 2),
                width,
                height,
                boxstyle=f"round,pad=0,rounding_size={min(r, width / 2)}",
                mutation_aspect=aspect,
                linewidth=0,
                facecolor=c,
            )
        )
        # square off the baseline (x = 0) end
        square = min(width / 2, r * 2)
        ax.add_patch(
            Rectangle((0 if v > 0 else -square, i - height / 2), square, height, lw=0, fc=c)
        )
    return ax


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path
