"""Column audit: every raw source column and every engineered model input.

Categories (assignment Section 5):
  * known-in-advance - part of the published schedule of the flight itself
  * static          - identity of airport / carrier (does not change over time)
  * observed-by-T   - something that had already happened / been observed at or before T
  * outcome-like    - this flight's own actual departure, taxi, arrival, delay causes,
                      or anything not available at T -> never used as an input

``feature_audit()`` returns the full table used in the report (Appendix) and checked
by ``tests/test_features.py`` to cover every model input.
"""
from __future__ import annotations

import pandas as pd

KIA, STA, OBS, OUT = "known-in-advance", "static", "observed-by-T", "outcome-like"

# ---- raw BTS columns ------------------------------------------------------------------
RAW = [
    ("Year / Quarter / Month / DayofMonth / FlightDate", KIA, "derived only",
     "Calendar date of the scheduled flight; Month not used as input (single year: December never seen in training)."),
    ("DayOfWeek", KIA, "used (day_of_week)", "Calendar property of the scheduled date."),
    ("Reporting_Airline / DOT_ID / IATA_CODE_Reporting_Airline", STA, "used (carrier)", "Operating carrier identity."),
    ("Tail_Number", KIA, "used for aircraft-rotation keys only",
     "Aircraft assigned to the leg; assumed published by T (rotation plans exist day-ahead). AMBIGUOUS: BTS stores the "
     "tail that finally operated - same-day swaps after T could leak; quantified via ablation."),
    ("Flight_Number_Reporting_Airline", KIA, "used as key (history)", "Marketing flight number in the schedule."),
    ("Origin* / Dest* (IDs, city, state, WAC)", STA, "used (origin, dest)", "Airport identity; IDs/cities redundant."),
    ("CRSDepTime", KIA, "used", "Scheduled departure (local); defines T and the target."),
    ("CRSArrTime", KIA, "used (validation, sched arrival)", "Scheduled arrival (local)."),
    ("CRSElapsedTime", KIA, "used", "Scheduled block time."),
    ("Distance / DistanceGroup", KIA, "used (distance)", "Great-circle distance of the scheduled route."),
    ("DepTimeBlk / ArrTimeBlk", KIA, "not used", "Redundant hourly bins of the scheduled times."),
    ("DepTime", OUT, "target only", "Actual gate departure of this flight - defines the label."),
    ("DepDelay / DepDelayMinutes / DepDel15 / DepartureDelayGroups", OUT, "target only",
     "Own departure delay = the label."),
    ("TaxiOut / WheelsOff", OUT, "never", "Own post-pushback events (after departure)."),
    ("WheelsOn / TaxiIn / ArrTime / ArrDelay* / ArrDel15 / ArrivalDelayGroups", OUT, "own: never; other flights: "
     "observed-by-T only", "Own arrival is after departure; arrivals of *other* flights used only if before T."),
    ("Cancelled / CancellationCode", OUT, "population filter only",
     "Cancellation decision time unknown; cancelled legs excluded from target, kept in schedule counts."),
    ("Diverted / Div* (35 columns)", OUT, "population note only", "Happens after departure."),
    ("ActualElapsedTime / AirTime", OUT, "never", "Own post-departure durations."),
    ("CarrierDelay / WeatherDelay / NASDelay / SecurityDelay / LateAircraftDelay", OUT, "never",
     "Delay-cause attribution, reported after the flight."),
    ("FirstDepTime / TotalAddGTime / LongestAddGTime", OUT, "never", "Gate-return events after pushback."),
    ("Flights", STA, "not used", "Always 1."),
]

# ---- engineered features: (name, category, justification) ----------------------------
FEATURES = {
    # schedule
    "dep_hour": (KIA, "Scheduled local departure hour."),
    "dep_time_sin": (KIA, "Cyclical encoding of scheduled clock time."),
    "dep_time_cos": (KIA, "Cyclical encoding of scheduled clock time."),
    "day_of_week": (KIA, "Weekday of the scheduled date."),
    "dow_sin": (KIA, "Cyclical weekday encoding."),
    "dow_cos": (KIA, "Cyclical weekday encoding."),
    "days_to_holiday": (KIA, "Signed days to nearest US federal holiday (fixed calendar)."),
    "crs_elapsed": (KIA, "Scheduled block time from the timetable."),
    "distance": (KIA, "Route distance."),
    "sched_speed_mph": (KIA, "Distance / scheduled block time - proxy for schedule padding."),
    "sched_dep_origin_1h": (KIA, "Departures scheduled at origin within +/-30 min (published timetable)."),
    "sched_arr_origin_1h": (KIA, "Arrivals scheduled at origin within +/-30 min (published timetable)."),
    "sched_arr_dest_1h": (KIA, "Arrivals scheduled at destination around scheduled arrival."),
    "sched_dep_dest_1h": (KIA, "Departures scheduled at destination around scheduled arrival."),
    "carrier_share_origin_1h": (KIA, "Carrier's share of scheduled origin departures that hour (hub banks)."),
    # static
    "carrier": (STA, "Operating carrier identity."),
    "origin": (STA, "Origin airport identity."),
    "dest": (STA, "Destination airport identity."),
    # aircraft
    "has_prev_leg": (KIA, "Whether the tail has an earlier scheduled leg (rotation plan)."),
    "sched_turn_min": (KIA, "Scheduled turnaround: this CRS dep - previous leg CRS arrival."),
    "prev_leg_gap_h": (KIA, "Hours between previous leg's and this leg's scheduled departures."),
    "prev_chain_ok": (KIA, "Previous leg's scheduled destination equals this origin."),
    "tail_legs_prior_18h": (KIA, "Legs this aircraft is scheduled to fly in the 18 h before."),
    "prev_dep_observed": (OBS, "Whether the inbound leg had left its gate by T."),
    "prev_dep_delay_est": (OBS, "Inbound leg delay if departed by T, else observable lower bound max(0, T - sched)."),
    "prev_dep_delay_obs": (OBS, "Inbound leg departure delay, only if departed by T (else missing)."),
    "prev_arr_observed": (OBS, "Whether the inbound leg had arrived by T."),
    "prev_arr_delay_obs": (OBS, "Inbound arrival delay, only if arrived by T."),
    "inbound_slack_est": (OBS, "Scheduled dep minus observed/projected inbound arrival (projection uses only T-info)."),
    "prev2_dep_delay_est": (OBS, "Two-legs-back delay (observed by T or lower bound)."),
    # realtime
    "origin_deps_obs_60m": (OBS, "Departures actually observed at origin in (T-60, T]."),
    "origin_late_frac_obs_60m": (OBS, "Share of those departures that were >= 15 min late."),
    "origin_mean_delay_obs_60m": (OBS, "Mean delay of departures observed at origin in (T-60, T]."),
    "dest_deps_obs_60m": (OBS, "Departures observed at the destination airport in (T-60, T]."),
    "dest_late_frac_obs_60m": (OBS, "Late share of destination-airport departures in (T-60, T]."),
    "dest_mean_delay_obs_60m": (OBS, "Mean delay of destination-airport departures in (T-60, T]."),
    "carrier_late_frac_obs_60m": (OBS, "Carrier's network-wide late share of departures in (T-60, T]."),
    "network_late_frac_obs_60m": (OBS, "National late share of departures in (T-60, T]."),
    "origin_late_known_frac_120m": (OBS, "Share of origin flights scheduled in (T-120, T-15] already known to be late at T."),
    "origin_late_known_n_120m": (OBS, "Count of such already-late origin flights (backlog)."),
    "carrier_origin_late_known_frac_120m": (OBS, "Same, restricted to this carrier at this origin."),
    "origin_arrs_obs_60m": (OBS, "Arrivals observed at origin in (T-60, T]."),
    "origin_mean_arr_delay_obs_60m": (OBS, "Mean arrival delay of those arrivals."),
    # weather
    "wx_origin_obs_age_min": (OBS, "Age of the latest usable METAR at T (valid <= T-10 min)."),
    "wx_dest_obs_age_min": (OBS, "Age of the latest usable destination METAR at T."),
}
for side in ("origin", "dest"):
    for v, txt in [("temp_f", "temperature"), ("dewpt_spread", "temperature-dewpoint spread (fog risk)"),
                   ("wind_kt", "wind speed"), ("gust_kt", "gust speed"), ("vis_mi", "visibility"),
                   ("ceiling_ft", "ceiling height"), ("precip_in", "hourly precipitation"),
                   ("flight_cat", "FAA flight category (VFR..LIFR)"), ("wx_thunder", "thunderstorm reported"),
                   ("wx_snow", "snow/ice pellets reported"), ("wx_freezing", "freezing precipitation/fog"),
                   ("wx_rain", "rain/drizzle"), ("wx_fog", "fog/mist/haze"),
                   ("vis_min_3h", "minimum visibility, 3 h before the report"),
                   ("wind_max_3h", "max wind, 3 h trailing"), ("gust_max_3h", "max gust, 3 h trailing"),
                   ("thunder_any_3h", "any thunderstorm, 3 h trailing"), ("snow_any_3h", "any snow, 3 h trailing"),
                   ("precip_max_3h", "max precipitation, 3 h trailing"),
                   ("flight_cat_max_3h", "worst flight category, 3 h trailing")]:
        FEATURES[f"wx_{side}_{v}"] = (OBS, f"{side.title()} METAR {txt}; latest report with valid <= T-10 min.")
# history
for name, txt in [("origin", "origin airport"), ("carrier_origin", "carrier at origin"), ("carrier", "carrier (all US)"),
                  ("route", "origin-destination route"), ("flightnum", "carrier + flight number"),
                  ("origin_hour", "origin x scheduled hour"), ("dest_outbound", "departures from the destination"),
                  ("tail", "this aircraft")]:
    for w in (1, 7, 28):
        for kind, d in [("late_rate", "LATE rate"), ("n", "number of departures"), ("mean_delay", "mean delay")]:
            FEATURES[f"hist_{name}_{kind}_{w}d"] = (
                OBS, f"{d} of {txt} over the {w} complete UTC day(s) before T's day (all departed before T).")


def feature_group_of(col: str) -> str:
    from src.features.engineering import feature_groups

    for g, cols in feature_groups([col]).items():
        if cols:
            return g
    return "?"


def feature_audit() -> pd.DataFrame:
    """Audit table for every engineered feature (category, group, justification)."""
    rows = [{"column": c, "category": cat, "group": feature_group_of(c), "justification": j}
            for c, (cat, j) in FEATURES.items()]
    return pd.DataFrame(rows)


def raw_audit() -> pd.DataFrame:
    return pd.DataFrame(RAW, columns=["raw_column(s)", "category", "use", "justification"])


def audit_for(columns: list[str]) -> pd.DataFrame:
    """Audit rows for the exact model input columns."""
    a = feature_audit().set_index("column")
    return a.loc[columns].reset_index()
