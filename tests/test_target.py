"""Target construction: LATE = 1 iff actual gate departure - scheduled departure >= 15 min."""
import numpy as np
import pandas as pd


def test_late_definition(national):
    e = national[national["target_eligible"]]
    assert ((e["dep_delay"] >= 15).astype(int) == e["LATE"].astype(int)).all()
    # actual - scheduled (both reconstructed in UTC) equals the reported delay
    assert np.allclose(e["t_act_dep"] - e["t_sched_dep"], e["dep_delay"])


def test_matches_bts_flag(national):
    e = national[national["target_eligible"] & national["DepDel15"].notna()]
    assert (e["LATE"] == e["DepDel15"]).all()


def test_cancelled_excluded(national):
    assert not national.loc[national["cancelled"], "target_eligible"].any()
    assert national.loc[national["cancelled"], "LATE"].isna().all()


def test_diverted_kept(national):
    d = national[national["diverted"]]
    assert d["target_eligible"].mean() > 0.99      # diverted flights did leave the gate


def test_boundary_cases(national):
    e = national[national["target_eligible"]]
    assert (e.loc[e["dep_delay"] == 15, "LATE"] == 1).all()
    assert (e.loc[e["dep_delay"] == 14, "LATE"] == 0).all()
    assert (e.loc[e["dep_delay"] < 0, "LATE"] == 0).all()


def test_manual_sample(national):
    """AA1 JFK-LAX 2025-01-01: scheduled 06:59, departed 06:56 (-3 min) -> LATE=0 (inspected in raw file)."""
    r = national[(national["carrier"] == "AA") & (national["flight_num"] == 1)
                 & (national["sched_date"] == pd.Timestamp("2025-01-01"))]
    assert len(r) == 1
    assert r["dep_delay"].iloc[0] == -3 and r["LATE"].iloc[0] == 0
