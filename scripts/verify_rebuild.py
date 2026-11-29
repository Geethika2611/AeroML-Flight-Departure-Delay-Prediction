"""Consistency check after extending the data with 2026: earlier-year flight ids and features unchanged.

Usage: python -m scripts.verify_rebuild <old_national.parquet> <old_features_T2h.parquet>
Compares the rebuilt tables with copies saved before the rebuild. Flight ids (``fid``) of 2025 must be
identical (so saved validation predictions stay aligned), and every feature of the Jan-Nov 2025 rows must be
identical except ``tail_legs_prior_18h`` (fixed float-epsilon bug) and a handful of weather values affected by
duplicate-timestamp METARs (now de-duplicated deterministically).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src.features.engineering import model_columns
from src.utils.config import project_path


def main(old_nat: str, old_feat: str) -> None:
    key = ["sched_date", "carrier", "flight_num", "origin", "dest", "sched_dep_local_min"]
    a = pd.read_parquet(old_nat, columns=["fid"] + key)
    b = pd.read_parquet(project_path("processed") / "flights_national.parquet", columns=["fid"] + key)
    b = b[b["sched_date"] <= "2025-12-31"]
    for df in (a, b):
        for c in ("carrier", "origin", "dest"):
            df[c] = df[c].astype(str)
    m = a.merge(b, on=key, suffixes=("_old", "_new"))
    assert len(m) == len(a) == len(b), (len(m), len(a), len(b))
    assert (m["fid_old"] == m["fid_new"]).all(), "2025 flight ids changed"
    print(f"fid check: {len(m):,} 2025 legs, ids identical")

    old = pd.read_parquet(old_feat)
    new = pd.read_parquet(project_path("processed") / "features_T2h.parquet")
    old = old[old["sched_date"] <= "2025-11-30"].set_index("fid").sort_index()
    new = new[new["sched_date"] <= "2025-11-30"].set_index("fid").sort_index()
    assert old.index.equals(new.index), "different Jan-Nov target rows"
    diff = {}
    for c in model_columns(old.reset_index()):
        x, y = old[c], new[c]
        if x.dtype == object or str(x.dtype).startswith("str"):
            n = int((x.astype(str) != y.astype(str)).sum())
        else:
            xv, yv = x.to_numpy(float), y.to_numpy(float)
            n = int((~((xv == yv) | (np.isnan(xv) & np.isnan(yv)))).sum())
        if n:
            diff[c] = n
    print(f"feature check on {len(old):,} Jan-Nov 2025 rows; differing columns: {diff}")
    # Allowed differences:
    #  * tail_legs_prior_18h - float-epsilon bug fixed (self-inclusion depended on the tail's code).
    #  * weather columns in < 0.01% of rows - 38 timestamps in the 2025 METAR files carry two *different*
    #    reports; de-duplication now uses a stable sort (keeps the last report deterministically) instead of
    #    an unstable one.
    other = {c: n for c, n in diff.items() if c != "tail_legs_prior_18h"}
    assert all(c.startswith("wx_") and n < 1e-4 * len(old) for c, n in other.items()), f"unexpected: {other}"
    print("VERIFY OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
