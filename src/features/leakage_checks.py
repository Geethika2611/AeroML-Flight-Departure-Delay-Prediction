"""Automated temporal-leakage checks.

1. **Static check** - no outcome-like column may be a model input
   (:data:`FORBIDDEN_COLUMNS`, :func:`assert_no_forbidden`).
2. **Future-invariance check** (:func:`future_invariance_report`) - an empirical,
   end-to-end test of the checkpoint rule. Pick a cut time C. Replace *everything that
   happens after C* with different but internally consistent values:

   * every departure after C is moved to a random later time (> C), its delay and
     LATE label recomputed;
   * every arrival after C is moved likewise;
   * every weather observation after C - latency gets random values.

   Then rebuild the features. For every flight whose checkpoint satisfies T <= C the
   features must be *bit-for-bit identical*: if any feature depended on information
   after T it would change. As a power check, the target flights' own outcomes do
   change under the corruption, so a leaky feature would be detected.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.engineering import WEATHER_VARS, build_feature_frame, model_columns

FORBIDDEN_COLUMNS = {
    "dep_delay", "LATE", "DepDel15", "t_act_dep", "t_act_arr", "arr_delay", "taxi_out", "cancelled",
    "diverted", "CancellationCode", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
    "LateAircraftDelay", "target_eligible", "DepTime", "WheelsOff", "WheelsOn", "TaxiIn", "ArrTime",
    "ActualElapsedTime", "AirTime", "DepDelayMinutes", "DepartureDelayGroups", "FirstDepTime",
    "TotalAddGTime", "LongestAddGTime", "fid", "T", "sched_date", "t_sched_dep",
}


def assert_no_forbidden(columns: list[str]) -> None:
    bad = sorted(set(columns) & FORBIDDEN_COLUMNS)
    assert not bad, f"outcome-like / identifier columns in model inputs: {bad}"


def corrupt_future(fl: pd.DataFrame, wx: pd.DataFrame, cut: float, latency: float,
                   seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return copies of (flights, weather) with all post-``cut`` events replaced."""
    rng = np.random.default_rng(seed)
    f = fl.copy()
    dep_future = f["t_act_dep"].to_numpy() > cut
    # whole minutes, like the real data (keeps all window sums exact in float64)
    new_dep = np.floor(cut) + rng.integers(1, 900, size=len(f))
    f.loc[dep_future, "t_act_dep"] = new_dep[dep_future]
    f.loc[dep_future, "dep_delay"] = f.loc[dep_future, "t_act_dep"] - f.loc[dep_future, "t_sched_dep"]
    f.loc[dep_future, "LATE"] = (f.loc[dep_future, "dep_delay"] >= 15).astype(float)
    arr_future = f["t_act_arr"].to_numpy() > cut
    new_arr = np.floor(cut) + rng.integers(1, 900, size=len(f))
    f.loc[arr_future, "t_act_arr"] = new_arr[arr_future]
    f.loc[arr_future, "arr_delay"] = f.loc[arr_future, "t_act_arr"] - f.loc[arr_future, "t_sched_arr"]
    w = wx.copy()
    w_future = w["t_obs"].to_numpy() > cut - latency
    for c in WEATHER_VARS:
        w.loc[w_future, c] = rng.uniform(0, 50, size=int(w_future.sum()))
    return f, w


def future_invariance_report(fl: pd.DataFrame, wx: pd.DataFrame, target_mask: np.ndarray, hours_before: float,
                             cut: float, latency: float) -> dict:
    """Build features before/after future corruption and compare flights with T <= cut."""
    base = build_feature_frame(fl, target_mask, hours_before, wx)
    fl2, wx2 = corrupt_future(fl, wx, cut, latency)
    pert = build_feature_frame(fl2, target_mask, hours_before, wx2)
    assert (base["fid"].to_numpy() == pert["fid"].to_numpy()).all()
    eligible = base["T"].to_numpy() <= cut
    cols = model_columns(base)
    changed = {}
    for c in cols:
        a, b = base.loc[eligible, c], pert.loc[eligible, c]
        if a.dtype == object or str(a.dtype).startswith("str"):
            diff = (a.astype(str) != b.astype(str)).sum()
        else:
            av, bv = a.to_numpy(float), b.to_numpy(float)
            diff = int((~((av == bv) | (np.isnan(av) & np.isnan(bv)))).sum())
        if diff:
            changed[c] = int(diff)
    own_outcome_changed = int((base.loc[eligible, "dep_delay"].to_numpy()
                               != pert.loc[eligible, "dep_delay"].to_numpy()).sum())
    # features of flights with T > cut are *allowed* to change; count them as a sanity signal
    later_changed = int(sum(
        (~np.isclose(base.loc[~eligible, c].to_numpy(float), pert.loc[~eligible, c].to_numpy(float),
                     equal_nan=True)).sum()
        for c in cols if base[c].dtype != object and not str(base[c].dtype).startswith("str")))
    return {"n_checked": int(eligible.sum()), "n_later": int((~eligible).sum()), "changed_features": changed,
            "own_outcome_changed": own_outcome_changed, "later_feature_values_changed": later_changed}
