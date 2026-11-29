# Data

Raw data are **not** committed (≈ 380 MB raw, ≈ 1.2 GB processed). Every file is
re-downloadable with the scripts below. Each download's URL, size, SHA-256 checksum and UTC timestamp
are logged in `raw/meta/download_manifest.json`. That file is committed and documents the download date.

| Folder | Content | Produced by |
|---|---|---|
| `raw/bts/ontime_YYYY_MM.zip` | BTS Reporting Carrier On-Time Performance, one zip per month: Jan–Dec 2025 (development) and Jan–Sep 2026 (test), unmodified | `python -m src.data.download bts` |
| `raw/weather/asos_XXX_{2025,2026}.csv` | IEM ASOS/METAR observations for the 40 busiest airports, 2024-12-25 – 2026-10-02 (two download windows), UTC | `python -m src.data.download weather --airports ...` (list in `scripts/run_pipeline.py`) |
| `raw/meta/download_manifest.json` | provenance log (URL, bytes, sha256, download time) | download module |
| `processed/flights_national.parquet` | cleaned national table (2025 + Jan–Sep 2026), UTC times, target | `python -m src.data.cleaning` |
| `processed/weather.parquet` | parsed METARs with derived ceiling / flight category / 3-h aggregates | `python -m src.data.weather` |
| `processed/features_T*.parquet` | modelling frames (10 hub origins) for each checkpoint T | `python -m scripts.build_dataset` |

## Sources and licences

1. **U.S. Bureau of Transportation Statistics (BTS)**: *Reporting Carrier On-Time Performance (1987–present)*,
   TranStats database, https://www.transtats.bts.gov/ (direct files:
   `https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{YYYY}_{M}.zip`).
   It is a U.S. federal government work and in the **public domain** (17 U.S.C. §105).
   The data are reported monthly by U.S. carriers with at least 0.5% of domestic scheduled-passenger revenue
   (14 CFR Part 234). Coverage is domestic, non-stop scheduled passenger flights of those carriers only.
2. **Iowa Environmental Mesonet (IEM), Iowa State University**: ASOS/AWOS METAR archive,
   https://mesonet.agron.iastate.edu/request/download.phtml . The observations originate from
   NOAA/NWS/FAA ASOS stations (U.S. government data, public domain). IEM provides them freely and asks for attribution.
3. **airportsdata** Python package (MIT licence), https://github.com/mborsetti/airportsdata. It provides IATA → IANA
   time zone and coordinates. PBI (Palm Beach) is missing from the package and is set manually to `America/New_York`.

Download dates: 2025 files on **2026-11-26**, 2026 files on **2026-11-27** (see the manifest for exact UTC timestamps).
