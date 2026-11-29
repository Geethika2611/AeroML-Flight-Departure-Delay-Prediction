"""Checkpoint-aware feature construction.

For every target flight *i* the checkpoint is

    T_i = floor_grid( t_sched_dep_i - hours_before * 60 )

(UTC minutes; flooring to a 5-minute grid only moves T earlier, i.e. it can only
remove information). Each feature belongs to one of five *groups* used throughout
the project (audit, ablation, explainability):

=================  ======================================================  ===========================
group              content                                                  availability class
=================  ======================================================  ===========================
schedule           calendar, clock time, block time, scheduled congestion  known in advance
static             carrier / origin / destination identity                 static
history            daily delay rates of the previous 1-28 days             observed by T (days < day(T))
realtime           airport / carrier / network activity in (T-W, T]        observed by T
aircraft           previous legs of the same tail number observed by T     known in advance + observed by T
weather            latest METAR at origin / destination with valid<=T-10m  observed by T
=================  ======================================================  ===========================

No feature uses the target flight's own actual times, delays, taxi times, delay
causes, or any event after T. ``tests/test_leakage.py`` verifies this empirically by
corrupting every post-T event and checking that features do not change.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

from src.features.historical_features import KeyedWindow, codes_for, safe_ratio
from src.utils.config import load_config
from src.utils.logging import get_logger

log = get_logger(__name__)

DAY = 1440.0

CATEGORICAL = ["carrier", "origin", "dest"]

WEATHER_VARS = ["temp_f", "dewpt_spread", "wind_kt", "gust_kt", "vis_mi", "ceiling_ft", "precip_in",
                "flight_cat", "wx_thunder", "wx_snow", "wx_freezing", "wx_rain", "wx_fog",
                "vis_min_3h", "wind_max_3h", "gust_max_3h", "thunder_any_3h", "snow_any_3h",
                "precip_max_3h", "flight_cat_max_3h"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def checkpoint_times(t_sched_dep: np.ndarray, hours_before: float, grid: int | None = None) -> np.ndarray:
    """Checkpoint T (UTC minutes) for each flight, floored to the grid."""
    grid = grid or load_config()["checkpoint"]["grid_minutes"]
    raw = np.asarray(t_sched_dep, dtype=np.float64) - hours_before * 60.0
    return np.floor(raw / grid) * grid


def _airport_codes(fl: pd.DataFrame) -> dict[str, int]:
    aps = pd.Index(sorted(set(fl["origin"].astype(str)) | set(fl["dest"].astype(str))))
    return {a: i for i, a in enumerate(aps)}


def _holiday_distance(dates: pd.Series) -> np.ndarray:
    """Signed days from the local scheduled date to the nearest US federal holiday."""
    years = sorted(set(dates.dt.year)) + [max(dates.dt.year) + 1, min(dates.dt.year) - 1]
    hol = np.array(sorted(pd.to_datetime(list(holidays.US(years=years).keys()))), dtype="datetime64[D]")
    d = dates.values.astype("datetime64[D]")
    pos = np.searchsorted(hol, d)
    nxt = hol[np.clip(pos, 0, len(hol) - 1)]
    prv = hol[np.clip(pos - 1, 0, len(hol) - 1)]
    dn = (nxt - d).astype(int)
    dp = (prv - d).astype(int)
    return np.where(np.abs(dn) <= np.abs(dp), dn, dp).astype(float)


# --------------------------------------------------------------------------------------
# feature groups
# --------------------------------------------------------------------------------------
def schedule_features(fl: pd.DataFrame, idx: np.ndarray, ap_code: dict[str, int]) -> pd.DataFrame:
    """Known-in-advance features (no dependence on T)."""
    f = fl.iloc[idx]
    out = pd.DataFrame(index=f.index)
    mins = f["sched_dep_local_min"].to_numpy(float)
    out["dep_hour"] = mins / 60.0
    out["dep_time_sin"] = np.sin(2 * np.pi * mins / DAY)
    out["dep_time_cos"] = np.cos(2 * np.pi * mins / DAY)
    dow = f["sched_date"].dt.day_of_week.to_numpy()
    out["day_of_week"] = dow
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    out["days_to_holiday"] = np.clip(_holiday_distance(f["sched_date"]), -10, 10)
    out["crs_elapsed"] = f["crs_elapsed"].to_numpy(float)
    out["distance"] = f["distance"].to_numpy(float)
    out["sched_speed_mph"] = safe_ratio(out["distance"].to_numpy(), out["crs_elapsed"].to_numpy() / 60.0)

    # Scheduled congestion from the published schedule (all legs, incl. later-cancelled)
    o = fl["origin"].astype(str).map(ap_code).to_numpy(float)
    d = fl["dest"].astype(str).map(ap_code).to_numpy(float)
    dep_idx = KeyedWindow(o, fl["t_sched_dep"].to_numpy())
    arr_idx = KeyedWindow(d, fl["t_sched_arr"].to_numpy())
    t = f["t_sched_dep"].to_numpy(float)
    ta = f["t_sched_arr"].to_numpy(float)
    qo, qd = o[idx], d[idx]
    out["sched_dep_origin_1h"] = dep_idx.query(qo, t - 30, t + 30)["n"]
    out["sched_arr_origin_1h"] = arr_idx.query(qo, t - 30, t + 30)["n"]
    out["sched_arr_dest_1h"] = arr_idx.query(qd, ta - 30, ta + 30)["n"]
    out["sched_dep_dest_1h"] = dep_idx.query(qd, ta - 30, ta + 30)["n"]
    # carrier's share of the origin's departures that hour
    co = codes_for(fl["carrier"], fl["origin"])
    co_idx = KeyedWindow(co, fl["t_sched_dep"].to_numpy())
    out["carrier_share_origin_1h"] = safe_ratio(co_idx.query(co[idx], t - 30, t + 30)["n"],
                                                out["sched_dep_origin_1h"].to_numpy())
    return out


def aircraft_features(fl: pd.DataFrame, idx: np.ndarray, T: np.ndarray) -> pd.DataFrame:
    """Rotation features from previous legs of the same tail number.

    Scheduled quantities (turnaround, leg index) are known in advance once the tail
    assignment is published. Outcomes of previous legs are used only if they had
    happened by T; otherwise only the observable *lower bound* of their delay is used
    (a leg scheduled before T that has not departed by T is at least T - sched late).
    """
    tcode = codes_for(fl["tail"])                       # NaN for missing tail numbers
    tail_order = np.lexsort((fl["t_sched_dep"].to_numpy(float), np.nan_to_num(tcode, nan=-1.0)))
    tail_sorted = tcode[tail_order]                     # NaN == NaN is False -> no chaining
    same_prev = np.r_[False, tail_sorted[1:] == tail_sorted[:-1]]
    same_prev2 = np.r_[False, False, tail_sorted[2:] == tail_sorted[:-2]] & same_prev
    prev_of = np.full(len(fl), -1, dtype=np.int64)
    prev2_of = np.full(len(fl), -1, dtype=np.int64)
    prev_of[tail_order[same_prev]] = tail_order[np.where(same_prev)[0] - 1]
    prev2_of[tail_order[same_prev2]] = tail_order[np.where(same_prev2)[0] - 2]

    f = fl.iloc[idx]
    p = prev_of[idx]
    p2 = prev2_of[idx]
    has = p >= 0
    has2 = p2 >= 0

    def g(col, which):
        arr = fl[col].to_numpy(float)
        return np.where(which >= 0, arr[np.where(which >= 0, which, 0)], np.nan)

    t_sched = f["t_sched_dep"].to_numpy(float)
    p_sched_dep, p_sched_arr = g("t_sched_dep", p), g("t_sched_arr", p)
    p_act_dep, p_act_arr = g("t_act_dep", p), g("t_act_arr", p)
    p2_act_dep, p2_sched_dep = g("t_act_dep", p2), g("t_sched_dep", p2)

    out = pd.DataFrame(index=f.index)
    out["has_prev_leg"] = has.astype(float)
    out["sched_turn_min"] = t_sched - p_sched_arr
    out["prev_leg_gap_h"] = (t_sched - p_sched_dep) / 60.0
    prev_dest = np.where(has, fl["dest"].astype(str).to_numpy()[np.where(has, p, 0)], None)
    out["prev_chain_ok"] = np.where(has, (prev_dest == f["origin"].astype(str).to_numpy()).astype(float), np.nan)
    # legs of this tail scheduled in the 18 hours before this flight (known in advance)
    tw = KeyedWindow(tcode, fl["t_sched_dep"].to_numpy())
    out["tail_legs_prior_18h"] = tw.query(tcode[idx], t_sched - 18 * 60, t_sched - 0.5)["n"]   # strictly earlier legs

    dep_obs = has & (p_act_dep <= T)
    out["prev_dep_observed"] = np.where(has, dep_obs.astype(float), np.nan)
    p_delay = p_act_dep - p_sched_dep
    lower_bound = np.maximum(0.0, T - p_sched_dep)
    out["prev_dep_delay_est"] = np.where(dep_obs, p_delay, np.where(has, lower_bound, np.nan))
    out["prev_dep_delay_obs"] = np.where(dep_obs, p_delay, np.nan)
    arr_obs = has & (p_act_arr <= T)
    out["prev_arr_observed"] = np.where(has, arr_obs.astype(float), np.nan)
    out["prev_arr_delay_obs"] = np.where(arr_obs, p_act_arr - p_sched_arr, np.nan)
    # estimated ready slack: scheduled departure minus (observed or projected) inbound arrival
    projected_arr = np.where(arr_obs, p_act_arr, p_sched_arr + np.maximum(out["prev_dep_delay_est"].to_numpy(), 0))
    out["inbound_slack_est"] = np.where(has, t_sched - projected_arr, np.nan)
    dep2_obs = has2 & (p2_act_dep <= T)
    out["prev2_dep_delay_est"] = np.where(dep2_obs, p2_act_dep - p2_sched_dep,
                                          np.where(has2, np.maximum(0.0, T - p2_sched_dep), np.nan))
    return out


def realtime_features(fl: pd.DataFrame, idx: np.ndarray, T: np.ndarray, ap_code: dict[str, int],
                      w_short: float, w_backlog: float) -> pd.DataFrame:
    """Airport / carrier / network activity observed in the window (T - W, T]."""
    elig = fl["target_eligible"].to_numpy()
    late = fl["LATE"].to_numpy(float)
    dly = np.clip(fl["dep_delay"].to_numpy(float), -30, 300)
    t_dep = np.where(elig, fl["t_act_dep"].to_numpy(float), np.nan)
    o = fl["origin"].astype(str).map(ap_code).to_numpy(float)
    d = fl["dest"].astype(str).map(ap_code).to_numpy(float)
    car = codes_for(fl["carrier"])
    f = fl.iloc[idx]
    out = pd.DataFrame(index=f.index)

    # departures that actually happened in (T-W, T]
    vals = {"late": np.where(elig, late, np.nan), "dly": np.where(elig, dly, np.nan)}
    dep_by_ap = KeyedWindow(o, t_dep, vals)
    for name, key in [("origin", o[idx]), ("dest", d[idx])]:
        r = dep_by_ap.query(key, T - w_short, T)
        out[f"{name}_deps_obs_{int(w_short)}m"] = r["n"]
        out[f"{name}_late_frac_obs_{int(w_short)}m"] = safe_ratio(r["late"], r["n"])
        out[f"{name}_mean_delay_obs_{int(w_short)}m"] = safe_ratio(r["dly"], r["n"])
    r = KeyedWindow(car, t_dep, vals).query(car[idx], T - w_short, T)
    out["carrier_late_frac_obs_60m"] = safe_ratio(r["late"], r["n"])
    r = KeyedWindow(np.zeros(len(fl)), t_dep, vals).query(np.zeros(len(idx)), T - w_short, T)
    out["network_late_frac_obs_60m"] = safe_ratio(r["late"], r["n"])

    # "late already known": a flight scheduled at s <= T-15 has a known LATE status at T
    # (it either departed before s+15 or it did not). Cancelled/no-departure legs are
    # observed as "not departed" and therefore count as late-known.
    late_known = np.where(elig, late, 1.0)
    sched = fl["t_sched_dep"].to_numpy(float)
    lk = KeyedWindow(o, sched, {"lk": late_known})
    r = lk.query(o[idx], T - w_backlog, T - 15)
    out["origin_late_known_frac_120m"] = safe_ratio(r["lk"], r["n"])
    out["origin_late_known_n_120m"] = r["lk"]
    co = codes_for(fl["carrier"], fl["origin"])
    r = KeyedWindow(co, sched, {"lk": late_known}).query(co[idx], T - w_backlog, T - 15)
    out["carrier_origin_late_known_frac_120m"] = safe_ratio(r["lk"], r["n"])

    # arrivals observed at the origin in (T-W, T]
    arr_dly = np.clip(fl["arr_delay"].to_numpy(float), -60, 300)
    ar = KeyedWindow(d, fl["t_act_arr"].to_numpy(float), {"dly": arr_dly}).query(o[idx], T - w_short, T)
    out["origin_arrs_obs_60m"] = ar["n"]
    out["origin_mean_arr_delay_obs_60m"] = safe_ratio(ar["dly"], ar["n"])
    return out


def history_features(fl: pd.DataFrame, idx: np.ndarray, T: np.ndarray, ap_code: dict[str, int]) -> pd.DataFrame:
    """Rolling delay statistics over complete UTC days strictly before day(T).

    An event contributes once its LATE status is known, i.e. at its actual departure
    time; it is bucketed by the UTC day of that time. Using only days < day(T)
    guarantees every contributing departure happened before T.
    """
    elig = fl["target_eligible"].to_numpy()
    late = np.where(elig, fl["LATE"].to_numpy(float), np.nan)
    dly = np.where(elig, np.clip(fl["dep_delay"].to_numpy(float), -30, 300), np.nan)
    ev_day = np.floor(fl["t_act_dep"].to_numpy(float) / DAY)
    ev_day = np.where(elig, ev_day, np.nan)
    q_day = np.floor(T / DAY)
    f = fl.iloc[idx]
    out = pd.DataFrame(index=f.index)
    hour = (fl["sched_dep_local_min"].to_numpy(float) // 60)

    specs = [
        ("origin", codes_for(fl["origin"]), [1, 7]),
        ("carrier_origin", codes_for(fl["carrier"], fl["origin"]), [7, 28]),
        ("carrier", codes_for(fl["carrier"]), [7]),
        ("route", codes_for(fl["origin"], fl["dest"]), [28]),
        ("flightnum", codes_for(fl["carrier"], fl["flight_num"]), [28]),
        ("origin_hour", codes_for(fl["origin"], pd.Series(hour)), [28]),
        ("dest_outbound", None, [7]),
        ("tail", codes_for(fl["tail"]), [7]),
    ]
    o = fl["origin"].astype(str).map(ap_code).to_numpy(float)
    d = fl["dest"].astype(str).map(ap_code).to_numpy(float)
    for name, codes, windows in specs:
        if name == "dest_outbound":     # how late are departures *from* the destination airport
            ev_key, q_key = o, d[idx]
        else:
            ev_key, q_key = codes, codes[idx]
        kw = KeyedWindow(ev_key, ev_day, {"late": late, "dly": dly})
        for w in windows:
            r = kw.query(q_key, q_day - 1 - w, q_day - 1)
            out[f"hist_{name}_late_rate_{w}d"] = safe_ratio(r["late"], r["n"])
            if name in ("origin", "route", "flightnum", "carrier_origin"):
                out[f"hist_{name}_n_{w}d"] = r["n"]
            if name in ("origin", "flightnum", "route"):
                out[f"hist_{name}_mean_delay_{w}d"] = safe_ratio(r["dly"], r["n"])
    return out


def weather_features(f: pd.DataFrame, T: np.ndarray, weather: pd.DataFrame, latency: float) -> pd.DataFrame:
    """Latest METAR at origin and destination with valid time <= T - latency (max age 3 h)."""
    out = pd.DataFrame(index=f.index)
    w = weather.sort_values("t_obs").copy()
    w["station"] = w["station"].astype(str)
    for side in ("origin", "dest"):
        q = pd.DataFrame({"row": np.arange(len(f)), "station": pd.Series(f[side].astype(str).to_numpy()).astype(str),
                          "tq": T - latency}).sort_values("tq")
        m = pd.merge_asof(q, w, left_on="tq", right_on="t_obs", by="station", direction="backward")
        m = m.sort_values("row")
        age = (m["tq"] - m["t_obs"]).to_numpy()
        stale = ~(age <= 180)
        cols = WEATHER_VARS if side == "origin" else ["vis_mi", "ceiling_ft", "wind_kt", "gust_kt", "flight_cat",
                                                       "wx_thunder", "wx_snow", "thunder_any_3h", "snow_any_3h",
                                                       "flight_cat_max_3h"]
        for c in cols:
            v = m[c].to_numpy(dtype=float, copy=True)
            v[stale] = np.nan
            out[f"wx_{side}_{c}"] = v
        out[f"wx_{side}_obs_age_min"] = np.where(stale, np.nan, age)
    return out


# --------------------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------------------
def build_feature_frame(fl: pd.DataFrame, target_mask: np.ndarray, hours_before: float,
                        weather: pd.DataFrame) -> pd.DataFrame:
    """Return the modelling frame (ids, split keys, target, features) for one checkpoint."""
    cfg = load_config()
    idx = np.where(target_mask)[0]
    f = fl.iloc[idx]
    T = checkpoint_times(f["t_sched_dep"].to_numpy(), hours_before)
    assert np.all(T <= f["t_sched_dep"].to_numpy() - hours_before * 60 + 1e-9)
    ap_code = _airport_codes(fl)
    log.info("building features for %d flights at T-%.1fh", len(idx), hours_before)

    parts = [
        f[["fid", "sched_date", "t_sched_dep", "carrier", "origin", "dest", "flight_num", "tail", "dep_delay",
           "LATE"]].copy(),
        schedule_features(fl, idx, ap_code),
        aircraft_features(fl, idx, T),
        realtime_features(fl, idx, T, ap_code, cfg["features"]["airport_window_min"],
                          cfg["features"]["backlog_window_min"]),
        history_features(fl, idx, T, ap_code),
        weather_features(f, T, weather, cfg["data"]["weather_latency_min"]),
    ]
    out = pd.concat(parts, axis=1)
    out["T"] = T
    for c in CATEGORICAL:
        out[c] = out[c].astype(str)
    out["LATE"] = out["LATE"].astype(int)
    return out.reset_index(drop=True)


def feature_groups(columns: list[str]) -> dict[str, list[str]]:
    """Map every model input column to its information group."""
    groups: dict[str, list[str]] = {g: [] for g in ["schedule", "static", "aircraft", "realtime",
                                                   "history", "weather"]}
    sched = {"dep_hour", "dep_time_sin", "dep_time_cos", "day_of_week", "dow_sin", "dow_cos",
             "days_to_holiday", "crs_elapsed", "distance", "sched_speed_mph", "sched_dep_origin_1h",
             "sched_arr_origin_1h", "sched_arr_dest_1h", "sched_dep_dest_1h", "carrier_share_origin_1h"}
    aircraft = {"has_prev_leg", "sched_turn_min", "prev_leg_gap_h", "prev_chain_ok", "tail_legs_prior_18h",
                "prev_dep_observed", "prev_dep_delay_est", "prev_dep_delay_obs", "prev_arr_observed",
                "prev_arr_delay_obs", "inbound_slack_est", "prev2_dep_delay_est"}
    for c in columns:
        if c in CATEGORICAL:
            groups["static"].append(c)
        elif c in sched:
            groups["schedule"].append(c)
        elif c in aircraft:
            groups["aircraft"].append(c)
        elif c.startswith("hist_"):
            groups["history"].append(c)
        elif c.startswith("wx_"):
            groups["weather"].append(c)
        elif c.endswith("m") and ("obs" in c or "known" in c):
            groups["realtime"].append(c)
        else:
            raise KeyError(f"feature {c!r} has no group - refusing to use an unaudited column")
    return groups


NON_FEATURES = ["fid", "sched_date", "t_sched_dep", "flight_num", "tail", "dep_delay", "LATE", "T"]


def model_columns(frame: pd.DataFrame) -> list[str]:
    """All audited model input columns of a feature frame."""
    cols = [c for c in frame.columns if c not in NON_FEATURES]
    feature_groups(cols)  # raises on any unaudited column
    return cols
