"""Airport metadata: IANA time zones and coordinates.

BTS on-time data report all clock times in *local* time of the respective airport.
To compare events at different airports with a checkpoint T we convert every
timestamp to UTC using the airport's IANA time zone from the ``airportsdata``
package (MIT licence, https://github.com/mborsetti/airportsdata).

A small manual override table covers codes that are missing or ambiguous in
``airportsdata`` (e.g. codes recently re-assigned). The conversion is validated
in :mod:`src.data.cleaning` by checking that ``sched_dep_utc + CRSElapsedTime``
reproduces the local scheduled arrival clock time at the destination.
"""
from __future__ import annotations

import airportsdata
import pandas as pd

# Manual overrides (IATA -> IANA tz). Filled only when the package lacks a code.
TZ_OVERRIDES: dict[str, str] = {
    "PBI": "America/New_York",   # Palm Beach Intl (FL); absent from the IATA table of airportsdata
}


def airport_table(codes: list[str]) -> pd.DataFrame:
    """Return a table (index=IATA) with tz, lat, lon, name, state for the given codes."""
    db = airportsdata.load("IATA")
    rows = []
    for c in sorted(set(codes)):
        rec = db.get(c)
        tz = TZ_OVERRIDES.get(c, rec["tz"] if rec else None)
        rows.append({
            "iata": c,
            "tz": tz,
            "lat": rec["lat"] if rec else None,
            "lon": rec["lon"] if rec else None,
            "name": rec["name"] if rec else None,
            "subd": rec["subd"] if rec else None,
        })
    return pd.DataFrame(rows).set_index("iata")
