"""Leakage tests: forbidden inputs, future invariance, fold-local preprocessing."""
import numpy as np
import pandas as pd
import pytest

from src.features.leakage_checks import FORBIDDEN_COLUMNS, assert_no_forbidden, future_invariance_report
from tests.conftest import HUBS

CUT = (pd.Timestamp("2025-03-09 18:00", tz="UTC") - pd.Timestamp("2025-01-01", tz="UTC")).total_seconds() / 60


def _mask(df):
    return (df["origin"].astype(str).isin(HUBS) & df["target_eligible"]
            & (df["sched_date"] >= "2025-03-08") & (df["sched_date"] <= "2025-03-11")).to_numpy()


def test_no_forbidden_columns_in_model_inputs():
    from src.features.engineering import model_columns
    from src.utils.config import project_path

    p = project_path("processed") / "features_T2h.parquet"
    if not p.exists():
        pytest.skip("features not built")
    cols = model_columns(pd.read_parquet(p).head(5))
    assert_no_forbidden(cols)
    assert "LATE" in FORBIDDEN_COLUMNS and "dep_delay" in FORBIDDEN_COLUMNS


@pytest.mark.parametrize("hours", [24.0, 2.0, 0.5])
def test_future_invariance(march_subset, weather, hours):
    rep = future_invariance_report(march_subset, weather, _mask(march_subset), hours, CUT, latency=10)
    assert rep["n_checked"] > 1000, rep
    assert rep["changed_features"] == {}, f"features depend on post-T information: {rep['changed_features']}"
    # power: the corruption really changed these flights' own outcomes and later flights' features
    assert rep["own_outcome_changed"] > 100
    assert rep["later_feature_values_changed"] > 0


def test_invariance_check_detects_a_planted_leak(march_subset, weather, monkeypatch):
    """Negative control: plant a leaky feature and confirm the check flags it."""
    from src.features import engineering

    original = engineering.schedule_features

    def leaky(fl, idx, ap_code):
        out = original(fl, idx, ap_code)
        out["crs_elapsed"] = fl["dep_delay"].to_numpy()[idx]     # own outcome disguised as a schedule field
        return out

    monkeypatch.setattr(engineering, "schedule_features", leaky)
    rep = future_invariance_report(march_subset, weather, _mask(march_subset), 2.0, CUT, latency=10)
    assert "crs_elapsed" in rep["changed_features"]


def test_preprocessing_fitted_on_training_rows_only():
    from src.models.preprocessing import make_preprocessor

    rng = np.random.default_rng(0)
    tr = pd.DataFrame({"x": rng.normal(0, 1, 500), "carrier": rng.choice(["AA", "DL"], 500),
                       "origin": "ATL", "dest": rng.choice(["LAX", "SEA"], 500)})
    te = pd.DataFrame({"x": rng.normal(100, 1, 500), "carrier": "ZZ", "origin": "ATL", "dest": "BOS"})
    tr.loc[:50, "x"] = np.nan
    ct = make_preprocessor("ohe_scaled", list(tr.columns)).fit(tr)
    imp = ct.named_transformers_["num"].named_steps["impute"]
    assert np.isclose(imp.statistics_[0], np.nanmedian(tr["x"]))           # median of the training rows
    sc = ct.named_transformers_["num"].named_steps["scale"]
    assert abs(sc.mean_[0]) < 1                                             # test-set mean (100) never seen
    out = ct.transform(te)                                                  # unseen categories are handled
    assert np.isfinite(out).all()
    nat = make_preprocessor("native", list(tr.columns)).fit(tr)
    assert "ZZ" not in nat.levels_["carrier"]
    assert nat.transform(te)["carrier"].isna().all()                        # unseen level -> missing
