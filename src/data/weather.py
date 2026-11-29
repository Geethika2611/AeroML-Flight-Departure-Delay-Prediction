"""Parse IEM ASOS/METAR observations into an hourly-or-better weather table.

Each METAR has a ``valid`` (observation) time in UTC. Reports are disseminated a few
minutes after ``valid``; at checkpoint T we therefore only use observations with
``valid <= T - latency`` (``weather_latency_min`` in the config).

Derived variables
-----------------
* ``ceiling_ft``: height of the lowest BKN/OVC/VV layer (no ceiling -> 25,000 ft cap).
* ``flight_cat``: FAA flight category 0=VFR, 1=MVFR, 2=IFR, 3=LIFR from ceiling/visibility.
* weather-phenomenon flags from ``wxcodes``: thunderstorm, snow, freezing, rain, fog/mist.
* 3-hour trailing aggregates (min visibility, max wind/gust, any thunderstorm/snow),
  computed per station over observations up to and including the current report.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.cleaning import EPOCH
from src.utils.config import project_path
from src.utils.logging import get_logger

log = get_logger(__name__)

NO_CEILING_FT = 25000.0


def _ceiling(df: pd.DataFrame) -> pd.Series:
    ceil = pd.Series(np.inf, index=df.index)
    for i in (1, 2, 3):
        cov = df[f"skyc{i}"].astype("string")
        lvl = pd.to_numeric(df[f"skyl{i}"], errors="coerce")
        is_ceil = cov.isin(["BKN", "OVC", "VV "]) | cov.str.strip().eq("VV")
        ceil = np.where(is_ceil.fillna(False) & lvl.notna(), np.minimum(ceil, lvl), ceil)
    ceil = pd.Series(ceil, index=df.index)
    return ceil.replace(np.inf, NO_CEILING_FT).clip(upper=NO_CEILING_FT)


def _flight_category(ceil: pd.Series, vis: pd.Series) -> pd.Series:
    cat = pd.Series(0, index=ceil.index, dtype="float64")
    cat[(ceil <= 3000) | (vis <= 5)] = 1
    cat[(ceil < 1000) | (vis < 3)] = 2
    cat[(ceil < 500) | (vis < 1)] = 3
    cat[vis.isna() & (ceil >= NO_CEILING_FT)] = np.nan
    return cat


def parse_station_file(paths: Path | list[Path]) -> pd.DataFrame:
    """Parse one station's IEM CSV file(s) into a clean per-observation table.

    Several download windows of the same station are concatenated *before* the trailing
    3-hour aggregates are computed, so the windows are continuous across file boundaries.
    """
    paths = [paths] if isinstance(paths, Path) else list(paths)
    path = paths[0]
    df = pd.concat([pd.read_csv(p, na_values=["M", ""], low_memory=False) for p in paths], ignore_index=True)
    if df.empty:
        return df
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    df = df.sort_values("valid", kind="stable").drop_duplicates("valid", keep="last")
    # station = IATA code from the file name (IEM may use an ICAO alias, e.g. PHNL for HNL)
    iata = path.stem.split("_")[1]
    out = pd.DataFrame({"station": [iata] * len(df)}, index=df.index)
    out["t_obs"] = (df["valid"] - EPOCH).dt.total_seconds() / 60.0
    for c, new in [("tmpf", "temp_f"), ("dwpf", "dewpt_f"), ("sknt", "wind_kt"), ("gust", "gust_kt"),
                   ("vsby", "vis_mi"), ("p01i", "precip_in"), ("alti", "altim_inhg")]:
        out[new] = pd.to_numeric(df[c], errors="coerce")
    out["gust_kt"] = out["gust_kt"].fillna(out["wind_kt"])
    out["dewpt_spread"] = out["temp_f"] - out["dewpt_f"]
    out["ceiling_ft"] = _ceiling(df)
    out["flight_cat"] = _flight_category(out["ceiling_ft"], out["vis_mi"])
    wx = df["wxcodes"].fillna("").astype(str)
    out["wx_thunder"] = wx.str.contains("TS").astype(float)
    out["wx_snow"] = wx.str.contains(r"SN|SG|PL|GS").astype(float)
    out["wx_freezing"] = wx.str.contains("FZ").astype(float)
    out["wx_rain"] = wx.str.contains(r"RA|DZ").astype(float)
    out["wx_fog"] = wx.str.contains(r"FG|BR|HZ").astype(float)
    # 3-hour trailing aggregates (inclusive of current observation, never future)
    s = out.set_index(pd.to_datetime(out["t_obs"], unit="m"))
    roll = s.rolling("3h")
    out["vis_min_3h"] = roll["vis_mi"].min().values
    out["wind_max_3h"] = roll["wind_kt"].max().values
    out["gust_max_3h"] = roll["gust_kt"].max().values
    out["thunder_any_3h"] = roll["wx_thunder"].max().values
    out["snow_any_3h"] = roll["wx_snow"].max().values
    out["precip_max_3h"] = roll["precip_in"].max().values
    out["flight_cat_max_3h"] = roll["flight_cat"].max().values
    return out.reset_index(drop=True)


def build_weather_table() -> pd.DataFrame:
    """Parse every downloaded station file into one table, saved to processed/."""
    files = sorted(project_path("raw_weather").glob("asos_*.csv"))
    by_station: dict[str, list[Path]] = {}
    for f in files:
        by_station.setdefault(f.stem.split("_")[1], []).append(f)
    frames = [parse_station_file(fs) for fs in by_station.values()]
    w = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    w = w.sort_values(["station", "t_obs"]).reset_index(drop=True)
    w.to_parquet(project_path("processed") / "weather.parquet", index=False)
    log.info("weather table: %d observations, %d stations", len(w), w["station"].nunique())
    return w


if __name__ == "__main__":
    build_weather_table()
