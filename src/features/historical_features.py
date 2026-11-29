"""Exact, vectorised time-window aggregations used by the checkpoint features.

The central primitive is :class:`KeyedWindow`: given *events* (key, time, values) it
answers, for many queries at once, "sum of values over events with the same key and
``lo < time <= hi``". Keys and times are packed into one sortable float code
``key * SCALE + (time + OFFSET)`` so each query is two binary searches on a single
sorted array plus a difference of cumulative sums - O((N + Q) log N), exact, and
with no possibility of seeing events outside the half-open window.

Every checkpoint feature is a call of the form ``query(keys, lo=T - W, hi=T)`` (or
with day indices for the daily rolling rates), so the guarantee "only events at or
before T" is enforced in one place and unit-tested in ``tests/test_features.py``.
"""
from __future__ import annotations

import numpy as np

SCALE = 1.0e7        # > span of times in minutes (+offset); keys * SCALE stays < 2**53
OFFSET = 1.0e6       # shift so that slightly negative times (Dec 2024) stay positive


class KeyedWindow:
    """Cumulative-sum index over (key, time) events for half-open window queries."""

    def __init__(self, keys: np.ndarray, times: np.ndarray, values: dict[str, np.ndarray] | None = None):
        keys = np.asarray(keys, dtype=np.float64)
        times = np.asarray(times, dtype=np.float64)
        ok = ~(np.isnan(keys) | np.isnan(times))
        values = values or {}
        for name, v in values.items():
            ok &= ~np.isnan(np.asarray(v, dtype=np.float64))
        assert np.all(times[ok] + OFFSET < SCALE) and np.all(times[ok] + OFFSET >= 0), "time out of range"
        code = keys[ok] * SCALE + times[ok] + OFFSET
        order = np.argsort(code, kind="stable")
        self.code = code[order]
        self.cum = {"n": np.arange(len(self.code) + 1, dtype=np.float64)}
        for name, v in values.items():
            vs = np.asarray(v, dtype=np.float64)[ok][order]
            self.cum[name] = np.concatenate([[0.0], np.cumsum(vs)])

    def query(self, keys: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict[str, np.ndarray]:
        """Sums over events with equal key and ``lo < time <= hi`` (NaN keys -> NaN)."""
        keys = np.asarray(keys, dtype=np.float64)
        for b in (lo, hi):   # packed codes are exact only for whole / half minutes (float64 spacing ~1e-5)
            b2 = 2 * np.asarray(b, dtype=np.float64)
            assert np.all(b2[np.isfinite(b2)] == np.round(b2[np.isfinite(b2)])), "window bounds must be k/2 minutes"
        bad = np.isnan(keys)
        k = np.where(bad, 0.0, keys)
        a = np.searchsorted(self.code, k * SCALE + np.asarray(lo, dtype=np.float64) + OFFSET, side="right")
        b = np.searchsorted(self.code, k * SCALE + np.asarray(hi, dtype=np.float64) + OFFSET, side="right")
        out = {}
        for name, c in self.cum.items():
            r = c[b] - c[a]
            r[bad] = np.nan
            out[name] = r
        return out


def safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num/den with NaN where den == 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def codes_for(*cols) -> np.ndarray:
    """Integer code for the combination of one or more categorical columns (NaN if any missing)."""
    import pandas as pd

    combined = np.zeros(len(cols[0]), dtype=np.int64)
    missing = np.zeros(len(cols[0]), dtype=bool)
    for c in cols:
        s = pd.Series(c)
        if isinstance(s.dtype, pd.CategoricalDtype):
            f, uniq = s.cat.codes.to_numpy(np.int64), s.cat.categories
        else:
            f, uniq = pd.factorize(s.to_numpy())
        missing |= f < 0
        combined = combined * (len(uniq) + 1) + (f + 1)
    out = pd.factorize(combined)[0].astype(np.float64)
    out[missing] = np.nan
    return out
