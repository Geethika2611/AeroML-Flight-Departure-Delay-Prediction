"""Unit tests of the window primitive, checkpoint construction and feature audit coverage."""
import numpy as np
import pandas as pd
import pytest

from src.features.engineering import checkpoint_times, feature_groups, model_columns
from src.features.historical_features import KeyedWindow
from src.utils.config import project_path


def _frame_head():
    p = project_path("processed") / "features_T2h.parquet"
    if not p.exists():
        pytest.skip("features not built")
    return pd.read_parquet(p).head(5)


def test_keyed_window_matches_brute_force():
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 5, 3000).astype(float)
    times = rng.uniform(0, 5000, 3000).round()
    vals = rng.normal(size=3000)
    kw = KeyedWindow(keys, times, {"v": vals})
    qk = rng.integers(0, 6, 400).astype(float)
    hi = rng.uniform(0, 5000, 400).round()
    lo = hi - rng.uniform(0, 300, 400).round()
    r = kw.query(qk, lo, hi)
    for i in range(400):
        m = (keys == qk[i]) & (times > lo[i]) & (times <= hi[i])
        assert r["n"][i] == m.sum()
        assert np.isclose(r["v"][i], vals[m].sum())


def test_keyed_window_excludes_future_and_boundary():
    kw = KeyedWindow(np.zeros(3), np.array([10.0, 20.0, 30.0]), {"v": np.ones(3)})
    r = kw.query(np.zeros(1), np.array([10.0]), np.array([20.0]))
    assert r["n"][0] == 1          # (10, 20] contains only t=20
    r = kw.query(np.zeros(1), np.array([0.0]), np.array([29.5]))
    assert r["n"][0] == 2          # event at 30 is after the window end


def test_nan_keys_give_nan():
    kw = KeyedWindow(np.array([0.0, np.nan]), np.array([1.0, 2.0]))
    r = kw.query(np.array([np.nan]), np.array([0.0]), np.array([5.0]))
    assert np.isnan(r["n"][0])


def test_checkpoint_never_after_rule():
    t = np.array([1000.0, 1003.0, 1007.5])
    for h in [0.5, 2, 24]:
        T = checkpoint_times(t, h, grid=5)
        assert np.all(T <= t - h * 60)
        assert np.all(T > t - h * 60 - 5)


def test_every_feature_is_grouped():
    cols = model_columns(_frame_head())
    groups = feature_groups(cols)
    assert sum(len(v) for v in groups.values()) == len(cols)


def test_feature_audit_table_covers_all_features():
    from src.features.audit import feature_audit

    cols = model_columns(_frame_head())
    audit = feature_audit()
    assert set(cols) <= set(audit["column"]), set(cols) - set(audit["column"])
    assert audit["category"].isin(["known-in-advance", "observed-by-T", "static", "outcome-like"]).all()


def test_chunked_build_equals_full_build(national, weather):
    """Building a chunk from a LOOKBACK_DAYS context window gives the same features as a larger window."""
    from scripts.build_dataset import LOOKAHEAD_DAYS, LOOKBACK_DAYS
    from src.features.engineering import build_feature_frame

    hubs = ["ATL", "ORD"]
    a, b = pd.Timestamp("2025-04-10"), pd.Timestamp("2025-04-11")
    big = national[(national["sched_date"] >= "2025-01-01") & (national["sched_date"] <= "2025-04-30")].reset_index(drop=True)
    small = big[(big["sched_date"] >= a - pd.Timedelta(days=LOOKBACK_DAYS))
                & (big["sched_date"] <= b + pd.Timedelta(days=LOOKAHEAD_DAYS))].reset_index(drop=True)

    def mask(df):
        return (df["origin"].astype(str).isin(hubs) & df["target_eligible"]
                & (df["sched_date"] >= a) & (df["sched_date"] <= b)).to_numpy()

    X1 = build_feature_frame(big, mask(big), 2.0, weather).set_index("fid").sort_index()
    X2 = build_feature_frame(small, mask(small), 2.0, weather).set_index("fid").sort_index()
    cols = model_columns(X1.reset_index())
    pd.testing.assert_frame_equal(X1[cols], X2[cols], check_exact=True)
