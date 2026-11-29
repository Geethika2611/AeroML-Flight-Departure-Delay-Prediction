"""Shared matplotlib style: validated categorical palette (fixed order), recessive axes."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.utils.config import project_path  # noqa: E402

# Categorical palette (validated for colour-vision deficiency, light surface) - fixed order.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_CMAP = "Blues"
DIV_CMAP = "RdBu_r"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 180, "savefig.bbox": "tight",
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 9.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "lines.linewidth": 2.0, "legend.frameon": False, "figure.facecolor": "white",
    })


def save(fig, name: str) -> Path:
    path = project_path("figures") / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


setup()
