"""Load, validate and clean the BTS on-time data; build the national flight table.

Key design decisions (all logged in ``outputs/tables/cleaning_log.csv``):

* **Times.** BTS clock times (``CRSDepTime``, ``DepTime``, ...) are hhmm in the *local*
  time of the airport. Actual departure is reconstructed as
  ``sched_dep + DepDelay`` (signed minutes), which is unambiguous across midnight,
  and cross-checked against the clock value ``DepTime``.
  All times are converted to UTC minutes since 2025-01-01 00:00 UTC so that events at
  different airports can be compared with a checkpoint T.
* **Cancelled flights** have no departure: kept in the *schedule* (they were
  published in advance and contribute to scheduled congestion) but excluded from
  the target population.
* **Diverted flights** did leave the gate, so their departure delay is well defined;
  they are kept in the target population (their arrival information is outcome-like
  and never used as a feature for the flight itself).
* **Extreme delays** are real operational events (e.g. overnight delays) and are kept;
  the binary target is insensitive to their magnitude.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.airports import airport_table
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger(__name__)

EPOCH = pd.Timestamp("2025-01-01 00:00", tz="UTC")

RAW_COLS = [
    "FlightDate", "Reporting_Airline", "Tail_Number", "Flight_Number_Reporting_Airline",
    "Origin", "Dest", "OriginState", "DestState", "CRSDepTime", "DepTime", "DepDelay",
    "DepDel15", "TaxiOut", "WheelsOff", "CRSArrTime", "ArrTime", "ArrDelay",
    "Cancelled", "CancellationCode", "Diverted", "CRSElapsedTime", "ActualElapsedTime",
    "Distance", "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay",
    "LateAircraftDelay",
]


def read_month(path: Path) -> pd.DataFrame:
    """Read one monthly BTS zip file (selected columns only)."""
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(z.open(name), usecols=RAW_COLS, low_memory=False,
                         dtype={"Tail_Number": "string", "CancellationCode": "string"})
    return df


def hhmm_to_min(x: pd.Series) -> pd.Series:
    """Convert an hhmm clock value (e.g. 1435, 2400) to minutes after local midnight."""
    x = pd.to_numeric(x, errors="coerce")
    return (x // 100) * 60 + (x % 100)


def local_to_utc_minutes(date: pd.Series, minutes: pd.Series, tz: pd.Series) -> pd.Series:
    """Convert local (date, minutes-after-midnight, IANA tz) to UTC minutes since EPOCH."""
    naive = pd.to_datetime(date) + pd.to_timedelta(minutes, unit="min")
    out = pd.Series(np.nan, index=date.index, dtype="float64")
    for zone, idx in tz.groupby(tz).groups.items():
        loc = naive.loc[idx].dt.tz_localize(zone, ambiguous=np.ones(len(idx), dtype=bool),
                                             nonexistent="shift_forward")
        out.loc[idx] = (loc.dt.tz_convert("UTC") - EPOCH).dt.total_seconds() / 60.0
    return out


def utc_minutes_to_local(minutes: pd.Series, tz: pd.Series) -> pd.Series:
    """Convert UTC minutes since EPOCH to naive local datetimes for each row's tz."""
    utc = EPOCH + pd.to_timedelta(minutes, unit="min")
    out = pd.Series(pd.NaT, index=minutes.index, dtype="datetime64[ns]")
    for zone, idx in tz.groupby(tz).groups.items():
        out.loc[idx] = utc.loc[idx].dt.tz_convert(zone).dt.tz_localize(None).values
    return out


class CleaningLog:
    """Records the number of rows affected by each cleaning step."""

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, step: str, n_affected: int, n_remaining: int | None, action: str, reason: str) -> None:
        """Add a step; a step with the same name (from another period) is accumulated."""
        for r in self.rows:
            if r["step"] == step:
                r["rows_affected"] += int(n_affected)
                if n_remaining is not None:
                    r["rows_remaining"] = (r["rows_remaining"] or 0) + int(n_remaining)
                break
        else:
            self.rows.append({"step": step, "rows_affected": int(n_affected),
                              "rows_remaining": None if n_remaining is None else int(n_remaining),
                              "action": action, "reason": reason})
        log.info("%-45s affected=%9d remaining=%s", step, n_affected, n_remaining)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def build_national_table() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean every configured period (year) and return (flights, cleaning_log).

    Each year is cleaned independently with identical code; flight ids (``fid``) are assigned
    by scheduled-time order within a year and offset by the previous years' row counts, so ids
    of earlier years never change when later data are added.
    """
    cfg = load_config()
    raw_dir = project_path("raw_bts")
    clog = CleaningLog()
    parts, offset = [], 0
    for period in cfg["data"]["periods"]:
        files = [raw_dir / f"ontime_{period['year']}_{m:02d}.zip" for m in period["months"]]
        missing = [f.name for f in files if not f.exists()]
        assert not missing, f"missing raw files: {missing}"
        out = _clean_period(pd.concat([read_month(f) for f in files], ignore_index=True), clog, period["year"])
        out.insert(0, "fid", np.arange(offset, offset + len(out), dtype=np.int64))
        offset += len(out)
        parts.append(out)
    out = pd.concat(parts, ignore_index=True)
    for c in ["carrier", "origin", "dest", "origin_state", "dest_state", "origin_tz", "dest_tz"]:
        out[c] = out[c].astype(str).astype("category")
    return out, clog.to_frame()


def _clean_period(df: pd.DataFrame, clog: "CleaningLog", year: int) -> pd.DataFrame:
    """Clean one period (all monthly files of one year), sorted by scheduled departure."""
    clog.add("raw rows (monthly files)", len(df), len(df), "load", "all reporting-carrier flights")

    df = df.rename(columns={
        "Reporting_Airline": "carrier", "Tail_Number": "tail", "Flight_Number_Reporting_Airline": "flight_num",
        "Origin": "origin", "Dest": "dest", "OriginState": "origin_state", "DestState": "dest_state",
        "Distance": "distance", "CRSElapsedTime": "crs_elapsed", "DepDelay": "dep_delay",
        "ArrDelay": "arr_delay", "TaxiOut": "taxi_out",
    })
    df["flight_date"] = pd.to_datetime(df["FlightDate"])
    df["cancelled"] = df["Cancelled"].fillna(0).astype(bool)
    df["diverted"] = df["Diverted"].fillna(0).astype(bool)

    # 1. duplicates on the natural key of a scheduled flight leg
    key = ["flight_date", "carrier", "flight_num", "origin", "dest", "CRSDepTime"]
    dup = df.duplicated(key, keep="first")
    df = df.loc[~dup].copy()
    clog.add("duplicate scheduled legs", dup.sum(), len(df), "drop", "same date/carrier/flight/route/CRS time")

    # 2. scheduled departure must be a valid clock time
    crs_dep_min = hhmm_to_min(df["CRSDepTime"])
    bad = crs_dep_min.isna() | (crs_dep_min < 0) | (crs_dep_min > 1440) | (df["CRSDepTime"] % 100 >= 60)
    df = df.loc[~bad].copy()
    clog.add("invalid/missing scheduled departure", bad.sum(), len(df), "drop", "cannot define T or target")

    # 3. airport time zones
    ap = airport_table(pd.concat([df["origin"], df["dest"]]).unique().tolist())
    missing_tz = ap.index[ap["tz"].isna()].tolist()
    bad = df["origin"].isin(missing_tz) | df["dest"].isin(missing_tz)
    df = df.loc[~bad].copy()
    clog.add("airport without time zone", bad.sum(), len(df), "drop", f"cannot convert to UTC {missing_tz}")
    df["origin_tz"] = df["origin"].map(ap["tz"])
    df["dest_tz"] = df["dest"].map(ap["tz"])

    # 4. UTC conversion of the schedule
    df["sched_dep_local_min"] = hhmm_to_min(df["CRSDepTime"])
    df["t_sched_dep"] = local_to_utc_minutes(df["flight_date"], df["sched_dep_local_min"], df["origin_tz"])
    df["t_sched_arr"] = df["t_sched_dep"] + df["crs_elapsed"]
    # validate tz conversion: scheduled arrival clock at destination must match CRSArrTime
    arr_local = utc_minutes_to_local(df["t_sched_arr"], df["dest_tz"])
    arr_clock = arr_local.dt.hour * 60 + arr_local.dt.minute
    crs_arr = hhmm_to_min(df["CRSArrTime"]) % 1440
    arr_mismatch = (arr_clock - crs_arr).abs() % 1440
    arr_mismatch = np.minimum(arr_mismatch, 1440 - arr_mismatch)
    n_mis = int((arr_mismatch > 1).sum())
    clog.add("tz validation: sched arr clock mismatch (>1 min)", n_mis, None, "flag",
             "sched-arr times of these rows set NaN")
    df.loc[arr_mismatch > 1, "t_sched_arr"] = np.nan

    # 5. actual departure (signed delay is authoritative); cross-check with clock DepTime
    df["t_act_dep"] = df["t_sched_dep"] + df["dep_delay"]
    dep_clock = hhmm_to_min(df["DepTime"]) % 1440
    implied = (df["sched_dep_local_min"] + df["dep_delay"]) % 1440
    dmis = (dep_clock - implied).abs()
    dmis = np.minimum(dmis, 1440 - dmis)
    inconsistent = (~df["cancelled"]) & df["dep_delay"].notna() & (dmis > 1)
    clog.add("DepTime vs CRSDepTime+DepDelay inconsistent", inconsistent.sum(), None, "flag",
             "excluded from target population")
    missing_dep = (~df["cancelled"]) & df["dep_delay"].isna()
    clog.add("not cancelled but missing DepDelay", missing_dep.sum(), None, "flag",
             "no observed departure; excluded from target population")

    # 6. actual arrival (only for completed, non-diverted flights)
    df["t_act_arr"] = np.where(df["diverted"] | df["cancelled"], np.nan, df["t_sched_arr"] + df["arr_delay"])

    clog.add("cancelled flights", df["cancelled"].sum(), None, "exclude from target",
             "no departure exists (assignment rule); kept in published schedule")
    clog.add("diverted flights", df["diverted"].sum(), None, "keep in target",
             "left the gate; departure delay well-defined")
    big = (df["dep_delay"] >= 600).sum()
    clog.add("departure delay >= 10 h (extreme)", big, None, "keep", "genuine long delays; target is binary")
    early = (df["dep_delay"] <= -60).sum()
    clog.add("departure >= 60 min early", early, None, "keep (inspected)", "rare schedule changes; LATE=0")

    df["target_eligible"] = (~df["cancelled"]) & df["dep_delay"].notna() & ~inconsistent
    thr = load_config()["target"]["late_threshold_min"]
    df["LATE"] = np.where(df["target_eligible"], (df["dep_delay"] >= thr).astype(float), np.nan)
    # BTS's own 15-min flag must agree with our construction
    chk = df["target_eligible"] & df["DepDel15"].notna()
    assert (df.loc[chk, "LATE"] == df.loc[chk, "DepDel15"]).all(), "LATE disagrees with BTS DepDel15"
    clog.add("target-eligible flights (national)", df["target_eligible"].sum(), None, "keep", "LATE defined")

    # local calendar fields of the scheduled departure (known in advance)
    sched_local = df["flight_date"] + pd.to_timedelta(df["sched_dep_local_min"], unit="min")
    df["sched_dep_local"] = sched_local
    df["sched_date"] = df["flight_date"]
    df["tail"] = df["tail"].astype("string").str.strip().replace({"": pd.NA})

    keep = ["flight_date", "sched_date", "sched_dep_local", "carrier", "tail", "flight_num", "origin", "dest",
            "origin_state", "dest_state", "origin_tz", "dest_tz", "distance", "crs_elapsed",
            "sched_dep_local_min", "t_sched_dep", "t_sched_arr", "t_act_dep", "t_act_arr", "dep_delay",
            "arr_delay", "taxi_out", "cancelled", "diverted", "CancellationCode", "target_eligible", "LATE",
            "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay", "DepDel15"]
    out = df[keep].sort_values("t_sched_dep").reset_index(drop=True)
    out.insert(0, "year", year)
    return out


def main() -> None:
    flights, clog = build_national_table()
    proc = project_path("processed")
    flights.to_parquet(proc / "flights_national.parquet", index=False)
    clog.to_csv(project_path("tables") / "cleaning_log.csv", index=False)
    ap = airport_table(pd.concat([flights["origin"].astype(str), flights["dest"].astype(str)]).unique().tolist())
    ap.to_csv(project_path("processed") / "airports.csv")
    log.info("saved national table: %d rows", len(flights))


if __name__ == "__main__":
    main()
