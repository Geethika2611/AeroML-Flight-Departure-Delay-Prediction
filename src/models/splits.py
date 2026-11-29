"""Time-only hold-out and forward-chaining validation folds.

All splits are on the *local scheduled departure date* of the flight at its origin
(``sched_date``), the natural operational "day" of a flight.

* Development: ``model_start`` .. ``dev_end`` (inclusive)
* Gap:         ``gap_days`` (>= 1 complete day, no rows used anywhere)
* Test:        ``test_start`` .. ``test_end`` - touched exactly once, by
               ``scripts/run_final_test.py``.

Forward-chaining folds: for a validation month starting at V, the training set is
every development day from ``model_start`` to V - 1 - ``fold_gap_days`` (one gap day
mirrors the final protocol), the validation set is the month itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.config import load_config


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp

    def masks(self, dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        d = pd.to_datetime(dates)
        tr = ((d >= self.train_start) & (d <= self.train_end)).to_numpy()
        va = ((d >= self.val_start) & (d <= self.val_end)).to_numpy()
        return tr, va


def make_folds(kind: str = "eval") -> list[Fold]:
    """Return the tuning (``kind='tuning'``) or evaluation (``kind='eval'``) folds."""
    s = load_config()["split"]
    start = pd.Timestamp(s["model_start"])
    gap = pd.Timedelta(days=s["fold_gap_days"])
    folds = []
    for f in s[f"{kind}_folds"]:
        vs, ve = pd.Timestamp(f["val_start"]), pd.Timestamp(f["val_end"])
        folds.append(Fold(f["name"], start, vs - gap - pd.Timedelta(days=1), vs, ve))
    for f in folds:
        assert f.train_end < f.val_start - gap + pd.Timedelta(days=1)
        assert f.val_end <= pd.Timestamp(s["dev_end"]), "validation must stay inside development"
    return folds


def dev_test_masks(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Development and test masks; gap days belong to neither."""
    s = load_config()["split"]
    d = pd.to_datetime(dates)
    dev = ((d >= pd.Timestamp(s["model_start"])) & (d <= pd.Timestamp(s["dev_end"]))).to_numpy()
    test = ((d >= pd.Timestamp(s["test_start"])) & (d <= pd.Timestamp(s["test_end"]))).to_numpy()
    gap_days = pd.to_datetime(s["gap_days"])
    assert not np.any(dev & test)
    assert not np.any(d[dev | test].isin(gap_days)), "gap day leaked into a split"
    assert (pd.Timestamp(s["test_start"]) - pd.Timestamp(s["dev_end"])).days >= 2, "need >= 1 full gap day"
    return dev, test
