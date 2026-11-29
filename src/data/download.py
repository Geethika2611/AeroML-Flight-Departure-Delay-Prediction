"""Reproducible acquisition of the raw data sources.

Sources
-------
1. BTS "Reporting Carrier On-Time Performance (1987-present)" monthly PREZIP files,
   U.S. Department of Transportation, Bureau of Transportation Statistics.
   Public domain (U.S. Government work, 17 U.S.C. 105).
2. Iowa Environmental Mesonet (IEM) ASOS/METAR archive, Iowa State University
   (data originate from NOAA/NWS/FAA ASOS stations; freely redistributable).
3. ``airportsdata`` Python package (MIT licence) for IATA -> IANA time zone, lat/lon.

Every download is logged with its URL, size, SHA-256 and UTC timestamp in
``data/raw/meta/download_manifest.json`` so that the download date is auditable.
Raw files are never modified after download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger(__name__)
# IEM station ids that differ from the IATA code (non-contiguous US uses ICAO ids)
IEM_ALIASES = {"HNL": "PHNL"}
HEADERS = {"User-Agent": "academic-flight-delay-project/1.0 (python-requests)"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_path() -> Path:
    return project_path("raw_meta") / "download_manifest.json"


def _update_manifest(entries: list[dict]) -> None:
    mp = _manifest_path()
    manifest = json.loads(mp.read_text()) if mp.exists() else {}
    for e in entries:
        manifest[e["file"]] = e
    mp.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _download(url: str, dest: Path, params: dict | None = None, retries: int = 4) -> dict:
    """Download ``url`` to ``dest`` (skipped if it already exists) and return a manifest entry."""
    if dest.exists() and dest.stat().st_size > 0:
        log.info("exists, skipping: %s", dest.name)
        return {}
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, params=params, headers=HEADERS, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            break
        except Exception as exc:  # noqa: BLE001 - network errors of many kinds
            log.warning("attempt %d failed for %s: %s", attempt, dest.name, exc)
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
    entry = {
        "file": str(dest.relative_to(project_path("raw_bts").parents[1])).replace("\\", "/"),
        "url": url if not params else requests.Request("GET", url, params=params).prepare().url,
        "bytes": dest.stat().st_size,
        "sha256": _sha256(dest),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    log.info("downloaded %s (%.1f MB)", dest.name, entry["bytes"] / 1e6)
    return entry


def download_bts() -> None:
    """Download all configured monthly BTS on-time files."""
    cfg = load_config()["data"]
    out = project_path("raw_bts")
    jobs = []
    for period in cfg["periods"]:
        for m in period["months"]:
            url = cfg["bts_url_template"].format(year=period["year"], month=m)
            jobs.append((url, out / f"ontime_{period['year']}_{m:02d}.zip"))
    with ThreadPoolExecutor(max_workers=4) as ex:
        entries = list(ex.map(lambda j: _download(*j), jobs))
    _update_manifest([e for e in entries if e])


def download_weather(airports: list[str]) -> None:
    """Download hourly/special METAR observations from IEM for the given IATA airports.

    IEM uses 3-letter FAA identifiers for US ASOS stations (the IATA code for all
    large US airports). Times are requested in UTC.
    """
    cfg = load_config()["data"]
    out = project_path("raw_weather")
    jobs = []
    for win, ap in [(w, a) for w in cfg["weather_windows"] for a in airports]:
        s, e = pd.Timestamp(win["start"]), pd.Timestamp(win["end"])
        params = {
            "station": IEM_ALIASES.get(ap, ap),
            "data": ["tmpf", "dwpf", "sknt", "gust", "vsby", "skyc1", "skyl1", "skyc2", "skyl2",
                     "skyc3", "skyl3", "wxcodes", "p01i", "alti"],
            "year1": s.year, "month1": s.month, "day1": s.day,
            "year2": e.year, "month2": e.month, "day2": e.day,
            "tz": "Etc/UTC", "format": "onlycomma", "latlon": "no", "elev": "no",
            "missing": "empty", "trace": "0.0001", "direct": "no", "report_type": [3, 4],
        }
        jobs.append((cfg["weather_url"], out / f"asos_{ap}_{win['tag']}.csv", params))
    entries = []
    for url, dest, params in jobs:  # sequential: be polite to the IEM service
        entries.append(_download(url, dest, params=params))
        time.sleep(1.0)
    _update_manifest([e for e in entries if e])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", choices=["bts", "weather"])
    ap.add_argument("--airports", nargs="*", default=[])
    args = ap.parse_args()
    if args.what == "bts":
        download_bts()
    else:
        download_weather(args.airports)
