"""Shared helpers for the report section modules (paths, number formatting, figure links)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.audit import feature_audit, raw_audit
from src.models.registry import MODELS
from src.utils.config import load_config, project_path

T = project_path("tables")
FIG = "../outputs/figures"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def fig(name, caption):
    return f"![{caption}]({FIG}/{name}.png)"


def pm(m, s, d=4):
    return f"{m:.{d}f} ± {s:.{d}f}"


def _row(bench, key):
    return bench.set_index("model").loc[key]
