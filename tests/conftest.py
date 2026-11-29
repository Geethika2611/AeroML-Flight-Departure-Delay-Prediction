"""Shared pytest fixtures (real processed data; tests skip if the pipeline has not run)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.utils.config import project_path

HUBS = ["ORD", "DEN", "DFW", "ATL", "CLT", "PHX", "LAX", "LAS", "SEA", "MCO"]


@pytest.fixture(scope="session")
def national() -> pd.DataFrame:
    p = project_path("processed") / "flights_national.parquet"
    if not p.exists():
        pytest.skip("run scripts/build_dataset.py first")
    return pd.read_parquet(p)


@pytest.fixture(scope="session")
def weather() -> pd.DataFrame:
    p = project_path("processed") / "weather.parquet"
    if not p.exists():
        pytest.skip("run scripts/build_dataset.py first")
    return pd.read_parquet(p)


@pytest.fixture(scope="session")
def march_subset(national: pd.DataFrame) -> pd.DataFrame:
    """All national legs scheduled 2025-03-01..03-12 (small enough for repeated feature builds)."""
    m = (national["sched_date"] >= "2025-03-01") & (national["sched_date"] <= "2025-03-12")
    return national.loc[m].reset_index(drop=True)
