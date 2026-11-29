"""Stage 2-4: clean raw data, parse weather, and build checkpoint feature frames.

Usage::

    python -m scripts.build_dataset              # all checkpoints in config
    python -m scripts.build_dataset --hours 2    # a single checkpoint
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.data import cleaning, weather
from src.features.engineering import build_feature_frame, model_columns, feature_groups
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger("build_dataset")


def hub_airports(fl: pd.DataFrame) -> list[str]:
    """Top-N origins by scheduled departures in the *development* period only."""
    cfg = load_config()
    dev = fl[(fl["sched_date"] <= pd.Timestamp(cfg["split"]["dev_end"]))]
    counts = dev["origin"].astype(str).value_counts()
    hubs = counts.head(cfg["data"]["n_hub_airports"])
    hubs.rename("dev_departures").to_frame().to_csv(project_path("tables") / "hub_airports.csv")
    return hubs.index.tolist()


def target_mask(fl: pd.DataFrame, hubs: list[str]) -> np.ndarray:
    s = load_config()["split"]
    d = fl["sched_date"]
    in_window = (d >= pd.Timestamp(s["model_start"])) & (d <= pd.Timestamp(s["test_end"]))
    not_gap = ~d.isin(pd.to_datetime(s["gap_days"]))
    return (fl["origin"].astype(str).isin(hubs) & fl["target_eligible"] & in_window & not_gap).to_numpy()


#: look-back context loaded with each chunk of target flights. Features look back at most 28
#: complete days (history) or to the aircraft's previous legs; 62 days covers both. The +2 days
#: cover the +/-30-min published-schedule windows of the chunk's last flights.
LOOKBACK_DAYS, LOOKAHEAD_DAYS = 62, 2


def target_chunks() -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Development year as one chunk, test period in quarterly chunks (bounded memory)."""
    s = load_config()["split"]
    chunks = [(pd.Timestamp(s["model_start"]), pd.Timestamp(s["dev_end"]))]
    start, end = pd.Timestamp(s["test_start"]), pd.Timestamp(s["test_end"])
    while start <= end:
        stop = min(end, (start + pd.offsets.QuarterEnd(0)).normalize())
        chunks.append((start, stop))
        start = stop + pd.Timedelta(days=1)
    return chunks


def build_chunked(fl: pd.DataFrame, wx: pd.DataFrame, hubs: list[str], hours: float) -> pd.DataFrame:
    """Build the feature frame chunk by chunk; each chunk sees all legs from LOOKBACK_DAYS before it."""
    mask_all = target_mask(fl, hubs)
    frames = []
    for a, b in target_chunks():
        ctx = ((fl["sched_date"] >= a - pd.Timedelta(days=LOOKBACK_DAYS))
               & (fl["sched_date"] <= b + pd.Timedelta(days=LOOKAHEAD_DAYS))).to_numpy()
        sub = fl.loc[ctx].reset_index(drop=True)
        m = mask_all[ctx] & ((sub["sched_date"] >= a) & (sub["sched_date"] <= b)).to_numpy()
        log.info("chunk %s..%s: %d target flights, %d context legs", a.date(), b.date(), int(m.sum()), len(sub))
        frames.append(build_feature_frame(sub, m, hours, wx))
    return pd.concat(frames, ignore_index=True)


def checkpoint_tag(h: float) -> str:
    return f"T{h:g}h".replace(".", "p")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, nargs="*", default=None)
    ap.add_argument("--skip-clean", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    proc = project_path("processed")
    if not args.skip_clean or not (proc / "flights_national.parquet").exists():
        cleaning.main()
        weather.build_weather_table()
    fl = pd.read_parquet(proc / "flights_national.parquet")
    wx = pd.read_parquet(proc / "weather.parquet")
    hubs = hub_airports(fl)
    log.info("hub airports: %s", hubs)
    hours = args.hours or cfg["checkpoint"]["horizon_hours_before"]
    for h in hours:
        t0 = time.time()
        X = build_chunked(fl, wx, hubs, h)
        cols = model_columns(X)
        X.to_parquet(proc / f"features_{checkpoint_tag(h)}.parquet", index=False)
        log.info("checkpoint %s: %d rows, %d features (%s) in %.0fs", checkpoint_tag(h), len(X), len(cols),
                 {k: len(v) for k, v in feature_groups(cols).items()}, time.time() - t0)


if __name__ == "__main__":
    main()
