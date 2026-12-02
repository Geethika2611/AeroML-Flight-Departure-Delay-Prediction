"""Prediction helpers for the Streamlit demo app (no Streamlit code in here).

Two uses:

* ``build_new_flight`` turns a handful of user inputs (date, time, airline, route and,
  optionally, what is known 2 hours before departure) into the 95-feature row that the
  final LightGBM model expects. Anything the user does not know is filled with *typical*
  values taken from the most recent 28 days of real data for the same flight / route /
  airport, so the row always looks like something the model has seen.
* ``past_flights`` / ``past_flight_row`` give the real feature rows and the model's stored
  test-set predictions for flights in the 2026 test period, with the actual outcome.

The model is the one saved by ``scripts/run_final_test.py``; the decision threshold is the
one chosen on validation data (``outputs/experiments/threshold_selection.json``).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import date, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.engineering import CATEGORICAL, _holiday_distance, feature_groups  # noqa: E402
from src.utils.config import load_config  # noqa: E402

MODEL_PATH = ROOT / "outputs" / "models" / "final_lightgbm.joblib"
FEATURES_PATH = ROOT / "data" / "processed" / "features_T2h.parquet"
TEST_PRED_PATH = ROOT / "outputs" / "experiments" / "predictions" / "test_final.parquet"
THRESHOLD_PATH = ROOT / "outputs" / "experiments" / "threshold_selection.json"
FULL_FILES = [MODEL_PATH, FEATURES_PATH, TEST_PRED_PATH]

# Demo bundle (scripts/build_app_demo.py): the final model plus the last 28 days of feature rows with
# their stored test predictions. Used when the full pipeline outputs are not present (fresh clone,
# hosted app).
DEMO_DIR = ROOT / "app" / "demo"
DEMO_MODEL = DEMO_DIR / "final_lightgbm.joblib"
DEMO_FLIGHTS = DEMO_DIR / "recent_flights.parquet"
DEMO_FILES = [DEMO_MODEL, DEMO_FLIGHTS]


def demo_mode() -> bool:
    """True when the full pipeline outputs are missing and the committed demo bundle is used."""
    return not all(p.exists() for p in FULL_FILES)

REF_DAYS = 28          # "recent data" window used for typical values
MIN_POOL = 15          # smallest number of matching flights we trust for a median
DAY_MIN = 24 * 60

GROUP_LABELS = {
    "aircraft": "Incoming aircraft",
    "realtime": "Delays already happening (last 1-2 h)",
    "history": "Recent track record (flight, route, airline, airport)",
    "weather": "Weather",
    "schedule": "Time, date & scheduled traffic",
    "static": "Airline & airports",
}

FRIENDLY = {
    "inbound_slack_est": "Spare time before the incoming plane is ready (min)",
    "prev_dep_delay_obs": "Incoming plane's departure delay (min)",
    "prev_dep_delay_est": "Incoming plane's estimated delay (min)",
    "prev_dep_observed": "Incoming plane already departed?",
    "prev_arr_observed": "Incoming plane already landed?",
    "prev_arr_delay_obs": "Incoming plane's arrival delay (min)",
    "prev2_dep_delay_est": "Plane's delay two legs back (min)",
    "sched_turn_min": "Scheduled turnaround time (min)",
    "prev_leg_gap_h": "Hours since previous leg was scheduled to leave",
    "has_prev_leg": "Plane flies an earlier leg today?",
    "prev_chain_ok": "Earlier leg ends at this airport?",
    "tail_legs_prior_18h": "Legs this plane flew in the last 18 h",
    "dest": "Destination airport",
    "carrier": "Airline",
    "origin": "Departure airport",
    "carrier_origin_late_known_frac_120m": "Airline's share of late flights here (last 2 h)",
    "carrier_late_frac_obs_60m": "Airline's share of late departures nationwide (last 1 h)",
    "origin_late_known_frac_120m": "Share of late flights at this airport (last 2 h)",
    "origin_late_known_n_120m": "Number of known-late flights here (last 2 h)",
    "origin_late_frac_obs_60m": "Share of departures that left late here (last 1 h)",
    "origin_mean_delay_obs_60m": "Average departure delay here (last 1 h)",
    "origin_mean_arr_delay_obs_60m": "Average arrival delay into this airport (last 1 h)",
    "dest_mean_delay_obs_60m": "Average departure delay at destination (last 1 h)",
    "network_late_frac_obs_60m": "Share of late departures nationwide (last 1 h)",
    "hist_flightnum_late_rate_28d": "This flight number's late rate (last 28 days)",
    "hist_flightnum_mean_delay_28d": "This flight number's average delay (last 28 days)",
    "hist_carrier_origin_late_rate_7d": "Airline's late rate at this airport (last 7 days)",
    "hist_carrier_origin_late_rate_28d": "Airline's late rate at this airport (last 28 days)",
    "hist_route_late_rate_28d": "Route's late rate (last 28 days)",
    "hist_origin_hour_late_rate_28d": "Late rate at this airport & hour (last 28 days)",
    "hist_origin_late_rate_7d": "Airport's late rate (last 7 days)",
    "hist_tail_late_rate_7d": "This plane's late rate (last 7 days)",
    "sched_dep_origin_1h": "Departures scheduled here within +/-30 min",
    "dep_time_cos": "Time of day",
    "dep_time_sin": "Time of day",
    "dep_hour": "Departure hour",
    "day_of_week": "Day of week",
    "days_to_holiday": "Days to nearest US holiday",
    "wx_origin_ceiling_ft": "Cloud ceiling at departure airport (ft)",
    "wx_dest_ceiling_ft": "Cloud ceiling at destination (ft)",
    "wx_origin_temp_f": "Temperature at departure airport (F)",
    "wx_origin_wx_thunder": "Thunderstorm at departure airport",
    "wx_origin_thunder_any_3h": "Thunderstorm at departure airport (last 3 h)",
    "wx_origin_wx_snow": "Snow at departure airport",
    "wx_origin_vis_mi": "Visibility at departure airport (mi)",
    "wx_origin_wind_kt": "Wind at departure airport (kt)",
    "wx_dest_wx_thunder": "Thunderstorm at destination",
}

# Weather presets: median METAR values of 2026 test-period hours with that condition at a
# hub airport (from data/processed/features_T2h.parquet), on top of a clear-sky default.
_CLEAR = dict(vis_mi=10.0, ceiling_ft=25000.0, flight_cat=0.0, precip_in=0.0, wx_thunder=0.0,
              wx_snow=0.0, wx_freezing=0.0, wx_rain=0.0, wx_fog=0.0, wind_kt=7.0, gust_kt=7.0)
WEATHER_PRESETS = {
    "clear": {},
    "rain": dict(vis_mi=7.0, ceiling_ft=4000.0, flight_cat=1.0, precip_in=0.01, wx_rain=1.0,
                 wind_kt=8.0, gust_kt=8.0, dewpt_spread=2.0),
    "low_vis": dict(vis_mi=2.0, ceiling_ft=600.0, flight_cat=2.0, wind_kt=6.0, gust_kt=6.0, dewpt_spread=2.0),
    "fog": dict(vis_mi=4.0, ceiling_ft=1100.0, flight_cat=2.0, wx_fog=1.0, wind_kt=6.0, gust_kt=6.0,
                dewpt_spread=1.0),
    "snow": dict(vis_mi=4.0, ceiling_ft=1900.0, flight_cat=1.0, wx_snow=1.0, temp_f=26.0,
                 wind_kt=10.0, gust_kt=11.0),
    "thunder": dict(vis_mi=10.0, ceiling_ft=8000.0, flight_cat=0.0, wx_thunder=1.0, temp_f=77.0,
                    wind_kt=9.0, gust_kt=10.0),
}
AIRPORT_QUANTILE = {"calm": 0.25, "some": 0.75, "heavy": 0.95}
ORIGIN_REALTIME = ["origin_late_frac_obs_60m", "origin_mean_delay_obs_60m", "origin_late_known_frac_120m",
                   "origin_late_known_n_120m", "carrier_origin_late_known_frac_120m",
                   "origin_mean_arr_delay_obs_60m"]
CHECKPOINT_MIN = 120   # the model predicts 2 hours before scheduled departure
FIRST_OF_DAY = dict(has_prev_leg=1.0, prev_chain_ok=1.0, sched_turn_min=606.0, prev_leg_gap_h=13.1,
                    tail_legs_prior_18h=1.0, prev_dep_observed=1.0, prev_dep_delay_est=3.0,
                    prev_dep_delay_obs=2.0, prev_arr_observed=1.0, prev_arr_delay_obs=0.0,
                    inbound_slack_est=581.0)


# --------------------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------------------
def missing_files() -> list[Path]:
    needed = (DEMO_FILES if demo_mode() else FULL_FILES) + [THRESHOLD_PATH]
    return [p for p in needed if not p.exists()]


def load_model():
    pipe = joblib.load(DEMO_MODEL if demo_mode() else MODEL_PATH)
    columns = list(pipe[0].feature_names_in_)
    return pipe, columns


def load_threshold() -> float:
    return round(float(json.loads(THRESHOLD_PATH.read_text())["threshold"]), 4)


def load_reference() -> pd.DataFrame:
    """All feature rows from the last REF_DAYS days of available data."""
    if demo_mode():
        return pd.read_parquet(DEMO_FLIGHTS).drop(columns="p")
    last = pd.read_parquet(FEATURES_PATH, columns=["sched_date"])["sched_date"].max()
    start = last - pd.Timedelta(days=REF_DAYS - 1)
    return pd.read_parquet(FEATURES_PATH, filters=[("sched_date", ">=", start)])


def load_test_index() -> pd.DataFrame:
    """2026 test flights with the final model's stored probability (all of them, or the demo's 28 days)."""
    cols = ["fid", "sched_date", "carrier", "origin", "dest", "flight_num", "dep_hour", "dep_delay", "LATE"]
    if demo_mode():
        return pd.read_parquet(DEMO_FLIGHTS, columns=cols + ["p"]).dropna(subset=["p"])
    pred = pd.read_parquet(TEST_PRED_PATH)
    first = pd.Timestamp(load_config()["split"]["test_start"])
    idx = pd.read_parquet(FEATURES_PATH, columns=cols, filters=[("sched_date", ">=", first)])
    return idx.merge(pred, on="fid", how="inner")


def past_flight_row(fid: int, day: pd.Timestamp) -> pd.DataFrame:
    src = DEMO_FLIGHTS if demo_mode() else FEATURES_PATH
    rows = pd.read_parquet(src, filters=[("sched_date", "==", day)])
    return rows[rows["fid"] == fid]


# --------------------------------------------------------------------------------------
# building a feature row for a new flight
# --------------------------------------------------------------------------------------
@dataclass
class FlightInput:
    day: date
    dep_time: time
    carrier: str
    origin: str
    dest: str
    flight_num: int | None = None
    inbound: str = "unknown"        # unknown | first | on_time | late
    inbound_delay: int = 0
    turn_min: int | None = None
    airport: str = "unknown"        # unknown | calm | some | heavy
    wx_origin: str = "unknown"      # unknown | clear | rain | low_vis | fog | snow | thunder
    wind_kt: int | None = None
    wx_dest: str = "unknown"


def _near_hour(frame: pd.DataFrame, hour: float, width: float = 1.0) -> pd.DataFrame:
    diff = (frame["dep_hour"] - hour).abs()
    return frame[np.minimum(diff, 24 - diff) <= width]


def _first_big(*pools: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    for name, pool in pools:
        if len(pool) >= MIN_POOL:
            return name, pool
    return pools[-1]


def typical_turn(ref: pd.DataFrame, carrier: str, origin: str, dest: str) -> int:
    pool = ref[(ref["carrier"] == carrier) & (ref["origin"] == origin) & (ref["dest"] == dest)]
    if len(pool) < MIN_POOL:
        pool = ref[(ref["carrier"] == carrier) & (ref["origin"] == origin)]
    v = pool["sched_turn_min"].median() if len(pool) else 60
    return int(np.clip(v if pd.notna(v) else 60, 20, 600))


def build_new_flight(inp: FlightInput, ref: pd.DataFrame, columns: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Return the one-row model input and a list of plain-English notes on how it was filled."""
    notes: list[str] = []
    numeric = [c for c in columns if c not in CATEGORICAL]
    hour = inp.dep_time.hour + inp.dep_time.minute / 60.0

    by_o = ref[ref["origin"] == inp.origin]
    by_co = by_o[by_o["carrier"] == inp.carrier]
    by_route = by_co[by_co["dest"] == inp.dest]
    by_flight = by_route[by_route["flight_num"] == inp.flight_num] if inp.flight_num else by_route.iloc[0:0]
    pool_name, pool = _first_big(
        (f"{inp.carrier} {inp.flight_num} {inp.origin}->{inp.dest}", by_flight),
        (f"{inp.carrier} {inp.origin}->{inp.dest}", by_route),
        (f"{inp.carrier} from {inp.origin}", by_co),
        (f"all flights from {inp.origin}", by_o),
    )
    notes.append(f"Typical values come from {len(pool):,} recent flights ({pool_name}), "
                 f"{ref['sched_date'].min():%d %b} - {ref['sched_date'].max():%d %b %Y}.")
    if inp.flight_num and len(by_flight) < MIN_POOL:
        notes.append(f"Flight number {inp.flight_num} has too little recent history on this route, "
                     "so the route's typical record is used instead.")

    row = pool[numeric].median()

    # --- schedule: computed exactly from the inputs
    mins = inp.dep_time.hour * 60 + inp.dep_time.minute
    dow = inp.day.weekday()
    row["dep_hour"] = mins / 60.0
    row["dep_time_sin"] = np.sin(2 * np.pi * mins / DAY_MIN)
    row["dep_time_cos"] = np.cos(2 * np.pi * mins / DAY_MIN)
    row["day_of_week"] = dow
    row["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    row["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    row["days_to_holiday"] = float(np.clip(_holiday_distance(pd.Series([pd.Timestamp(inp.day)]))[0], -10, 10))
    od = by_o[by_o["dest"] == inp.dest]
    if len(od):
        row["crs_elapsed"] = (by_route if len(by_route) else od)["crs_elapsed"].median()
        row["distance"] = od["distance"].median()
    row["sched_speed_mph"] = row["distance"] / (row["crs_elapsed"] / 60.0) if row["crs_elapsed"] else np.nan

    # scheduled traffic & time-of-day dependent signals: same airport, similar hour
    o_hour = _near_hour(by_o, hour)
    o_hour = o_hour if len(o_hour) >= MIN_POOL else by_o
    co_hour = _near_hour(by_co, hour)
    co_hour = co_hour if len(co_hour) >= MIN_POOL else by_co
    d_hour = _near_hour(ref[ref["dest"] == inp.dest], hour)
    for c in ["sched_dep_origin_1h", "sched_arr_origin_1h", "hist_origin_hour_late_rate_28d"]:
        row[c] = o_hour[c].median()
    row["carrier_share_origin_1h"] = co_hour["carrier_share_origin_1h"].median()
    if len(d_hour) >= MIN_POOL:
        row["sched_arr_dest_1h"] = d_hour["sched_arr_dest_1h"].median()
        row["sched_dep_dest_1h"] = d_hour["sched_dep_dest_1h"].median()

    realtime = [c for c in numeric if c.endswith("m") and ("obs" in c or "known" in c)]
    for c in realtime:
        src = co_hour if c.startswith("carrier") else o_hour
        row[c] = src[c].median()
    for c in [c for c in numeric if c.startswith("wx_origin_")]:
        row[c] = o_hour[c].median()

    # --- departure airport right now
    if inp.airport in AIRPORT_QUANTILE:
        q = AIRPORT_QUANTILE[inp.airport]
        for c in ORIGIN_REALTIME:
            row[c] = by_o[c].quantile(q)
        row["network_late_frac_obs_60m"] = ref["network_late_frac_obs_60m"].quantile(min(q, 0.9))
        row["carrier_late_frac_obs_60m"] = by_co["carrier_late_frac_obs_60m"].quantile(min(q, 0.9))

    # --- incoming aircraft
    if inp.inbound == "first":
        # First flight of the day: in the data the plane's previous leg is last night's arrival
        # (a flight with no previous leg at all almost never occurs, so the model has not learnt it).
        # Values are medians of 2026 flights whose scheduled turnaround was 6-20 hours.
        row.update(pd.Series(FIRST_OF_DAY))
    elif inp.inbound in ("on_time", "late"):
        d = float(inp.inbound_delay if inp.inbound == "late" else 0)
        turn = float(inp.turn_min if inp.turn_min else typical_turn(ref, inp.carrier, inp.origin, inp.dest))
        block = row["prev_leg_gap_h"] * 60 - row["sched_turn_min"]
        block = float(np.clip(block, 45, 400)) if pd.notna(block) else 120.0
        gap = turn + block                                   # minutes between the two scheduled departures
        landed = (turn - d) >= CHECKPOINT_MIN                # inbound arrival happens before the checkpoint
        row["has_prev_leg"] = 1.0
        row["prev_chain_ok"] = 1.0
        row["sched_turn_min"] = turn
        row["prev_leg_gap_h"] = gap / 60.0
        row["tail_legs_prior_18h"] = max(1.0, row["tail_legs_prior_18h"]) if pd.notna(row["tail_legs_prior_18h"]) else 1.0
        row["prev_dep_observed"] = 1.0                       # the user is telling us its delay
        row["prev_dep_delay_est"] = d
        row["prev_dep_delay_obs"] = d
        row["prev_arr_observed"] = float(landed)
        row["prev_arr_delay_obs"] = d if landed else np.nan
        row["inbound_slack_est"] = turn - max(d, 0.0)

    # --- weather
    if inp.wx_origin in WEATHER_PRESETS:
        w = {**_CLEAR, **WEATHER_PRESETS[inp.wx_origin]}
        if inp.wind_kt is not None:
            w["wind_kt"] = float(inp.wind_kt)
            w["gust_kt"] = max(w["gust_kt"], float(inp.wind_kt))
        for k in ["vis_mi", "ceiling_ft", "flight_cat", "precip_in", "wx_thunder", "wx_snow", "wx_freezing",
                  "wx_rain", "wx_fog", "wind_kt", "gust_kt"]:
            row[f"wx_origin_{k}"] = w[k]
        for k in ["temp_f", "dewpt_spread"]:
            if k in w:
                row[f"wx_origin_{k}"] = w[k]
        row["wx_origin_vis_min_3h"] = w["vis_mi"]
        row["wx_origin_wind_max_3h"] = w["wind_kt"]
        row["wx_origin_gust_max_3h"] = w["gust_kt"]
        row["wx_origin_thunder_any_3h"] = w["wx_thunder"]
        row["wx_origin_snow_any_3h"] = w["wx_snow"]
        row["wx_origin_precip_max_3h"] = w["precip_in"]
        row["wx_origin_flight_cat_max_3h"] = w["flight_cat"]
    elif inp.wind_kt is not None:
        row["wx_origin_wind_kt"] = row["wx_origin_wind_max_3h"] = float(inp.wind_kt)
    if inp.wx_dest in WEATHER_PRESETS:
        w = {**_CLEAR, **WEATHER_PRESETS[inp.wx_dest]}
        for k in ["vis_mi", "ceiling_ft", "wind_kt", "gust_kt", "flight_cat", "wx_thunder", "wx_snow"]:
            row[f"wx_dest_{k}"] = w[k]
        row["wx_dest_thunder_any_3h"] = w["wx_thunder"]
        row["wx_dest_snow_any_3h"] = w["wx_snow"]
        row["wx_dest_flight_cat_max_3h"] = w["flight_cat"]
        if pd.isna(row["wx_dest_obs_age_min"]):
            row["wx_dest_obs_age_min"] = 30.0

    out = pd.DataFrame([row])
    out["carrier"], out["origin"], out["dest"] = inp.carrier, inp.origin, inp.dest
    return out[columns], notes


# --------------------------------------------------------------------------------------
# prediction & explanation
# --------------------------------------------------------------------------------------
def predict(pipe, X: pd.DataFrame) -> float:
    return float(pipe.predict_proba(X)[:, 1][0])


def make_explainer(pipe):
    import shap
    return shap.TreeExplainer(pipe[-1])


def explain(pipe, explainer, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """SHAP contributions (log-odds) per feature and per feature group, plus the base probability."""
    Xt = pipe[0].transform(X)
    sv = explainer.shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    sv = np.asarray(sv)[0]
    base = float(np.ravel(explainer.expected_value)[-1])
    cols = list(X.columns)
    g_of = {c: g for g, cs in feature_groups(cols).items() for c in cs}
    feats = pd.DataFrame({
        "feature": cols,
        "label": [FRIENDLY.get(c, c.replace("_", " ")) for c in cols],
        "group": [GROUP_LABELS[g_of[c]] for c in cols],
        "value": [X.iloc[0][c] for c in cols],
        "shap": sv,
    })
    feats = feats.reindex(feats["shap"].abs().sort_values(ascending=False).index)
    groups = feats.groupby("group", as_index=False)["shap"].sum()
    groups = groups.reindex(groups["shap"].abs().sort_values(ascending=False).index)
    return feats, groups, 1.0 / (1.0 + np.exp(-base))


def format_value(feature: str, value) -> str:
    if isinstance(value, str):
        return value
    if value is None or pd.isna(value):
        return "unknown"
    if feature in ("dep_time_cos", "dep_time_sin"):
        return "(time of day)"
    if "frac" in feature or "rate" in feature or feature == "carrier_share_origin_1h":
        return f"{value:.0%}"
    if feature in ("has_prev_leg", "prev_dep_observed", "prev_arr_observed", "prev_chain_ok") \
            or feature.startswith(("wx_origin_wx_", "wx_dest_wx_")) or feature.endswith("_any_3h"):
        return "yes" if value >= 0.5 else "no"
    return f"{value:,.0f}" if abs(value) >= 10 else f"{value:.1f}"
