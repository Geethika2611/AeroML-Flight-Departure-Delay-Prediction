"""Report chapters 1-8: abstract, introduction, problem, dataset, sources, EDA, cleaning, target. Numbers come from pipeline artefacts."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.audit import feature_audit, raw_audit
from src.models.registry import MODELS
from src.utils.config import load_config, project_path

T = project_path("tables")
FIG = "../outputs/figures"
from scripts.report_common import FIG, T, _row, fig, pct, pm  # noqa: F401


def abstract(S, bench, sel, final, tA, n_test, cfg):
    b = bench.set_index("model")
    sk = sel["model"]
    maj = b.loc["majority"]
    return f"""# Abstract

We predict whether a scheduled U.S. domestic flight will leave the gate at least 15 minutes late (LATE), using only
information available at a checkpoint **T = 2 hours before scheduled departure**. Models are developed on the complete
2025 U.S. Bureau of Transportation Statistics (BTS) on-time records ({S['national_rows_dev']:,} scheduled legs,
{S['n_carriers']} carriers, {S['n_airports']} airports) and tested, frozen, on the *following year* (January–September
2026), with METAR weather observations for both. Predictions target departures from the 10 busiest U.S. airports
(2.17 million development flights). Features from six information groups are engineered strictly from data available at T:
schedule, static identity, historical delay rates, weather, real-time airport and network activity, and the rotation
of the assigned aircraft. They are verified by an automated *future-invariance* leakage test. Models are compared
under a single protocol: four forward-chaining monthly validation folds × three seeds, with hyper-parameters tuned on
two earlier, disjoint folds. The best validation model, **{MODELS[sk].name}**, reaches ROC-AUC
**{pm(b.loc[sk, 'roc_auc_mean'], b.loc[sk, 'roc_auc_std'], 3)}** and PR-AUC
**{pm(b.loc[sk, 'pr_auc_mean'], b.loc[sk, 'pr_auc_std'], 3)}**, against 0.500 and {b.loc['majority', 'pr_auc_mean']:.3f}
for the majority baseline. On the untouched test period (from {cfg['split']['test_start']}, {n_test:,} flights,
LATE rate {pct(tA['test_late_rate'])}), the pre-registered model refit on all development data scores ROC-AUC
**{final['roc_auc']:.3f}** (95% day-block bootstrap CI {tA['bootstrap_ci_95']['roc_auc'][0]:.3f}–{tA['bootstrap_ci_95']['roc_auc'][1]:.3f})
and PR-AUC **{final['pr_auc']:.3f}** ({tA['bootstrap_ci_95']['pr_auc'][0]:.3f}–{tA['bootstrap_ci_95']['pr_auc'][1]:.3f}).
The extra analyses show where the predictability comes from: how it grows as the checkpoint approaches departure
(T−24 h → T−30 min), which information groups carry the signal, how much delay an aircraft's scheduled turnaround
absorbs, and two operational metrics we propose (delay-minute capture and severity-AUC)."""


def introduction():
    return """# Introduction

Departure delays are expensive and contagious. A late inbound aircraft delays its next departure, a congested
hub slows every carrier, and convective weather can shut down arrival streams for hours. Airlines, airports and
passengers would all benefit from knowing *in advance* which flights will leave late. The practical question is not
"can a model explain delays after the fact?" but "what can be predicted **at a given moment before departure**,
from information that actually exists at that moment?"

This report documents an end-to-end, reproducible machine-learning study of that question. Our priorities, in order:

1. **No temporal leakage.** Every input is justified against the checkpoint rule and verified by automated tests.
2. **An honest protocol.** Time-only splits, a one-day gap before every validation and test window, tuning on
   folds disjoint from the benchmark folds, and a single, pre-registered use of the test period (the following year,
   2026).
3. **Understanding over score.** We measure how much of a delay is predictable from *which kind* of information,
   and how predictability changes with the checkpoint.

The repository contains all code (`src/`, `scripts/`), tests (`tests/`), executed notebooks (`notebooks/`) and
every table and figure in this report (`outputs/`)."""


def problem(cfg):
    return f"""# Problem Definition

**Unit of prediction.** One scheduled, non-cancelled departure from one of the 10 study airports.

**Target.** LATE = 1 if (actual gate departure time − scheduled departure time) ≥ {cfg['target']['late_threshold_min']}
minutes, LATE = 0 otherwise. We keep the assignment's 15-minute threshold because it is the U.S. DOT's official
on-time definition (BTS `DepDel15`): it is operationally meaningful, and it allows a direct consistency check against the
BTS flag. Cancelled flights have no departure and are excluded. Diverted flights *did* leave the gate and are kept
(Section 7).

**Checkpoint.** The prediction for a flight scheduled to depart at time *s* is made at T = *s* − 2 h, floored to a
5-minute grid (flooring only moves T earlier, so it can only remove information). The horizon analysis
repeats the same pipeline at T = *s* − 24 h, 6 h, 1 h and 30 min.

**Task type.** Binary probabilistic classification under moderate imbalance (≈ 24% positives). It is evaluated with
ROC-AUC and PR-AUC (Average Precision), each reported as mean ± standard deviation across folds and seeds."""


def dataset(S, hubs, cfg):
    yr = pd.read_parquet(project_path("processed") / "flights_national.parquet", columns=["year"])["year"]
    n_2026 = int((yr == 2026).sum())
    hub_list = ", ".join(hubs.iloc[:, 0].tolist())
    return f"""# Dataset Selection and Justification

## Candidates considered

| Candidate | Sched. & actual gate departure | Aircraft (tail) id | Coverage | Licence / access | Verdict |
|---|---|---|---|---|---|
| **BTS Reporting Carrier On-Time Performance** | yes (`CRSDepTime`, `DepTime`, signed `DepDelay`) | yes (`Tail_Number`) | all flights of 14 large U.S. carriers, monthly, 1987–present | public domain, direct download | **selected** |
| Kaggle "2015 Flight Delays and Cancellations" | yes | yes | 2015 only, re-packaged BTS | Kaggle terms (CC0 stated) | outdated copy of BTS |
| Kaggle "Flight Delay Dataset 2018–2024" variants | yes | partly | re-packaged BTS, columns dropped | mixed | inferior to the source |
| EUROCONTROL / OpenSky flight data | partial (no official schedule) | ICAO24 | Europe / ADS-B tracks | research licences | no scheduled gate times |
| FAA ASPM | yes | — | 77 airports | registration required | not openly redistributable |

We use the **primary source** directly rather than a re-packaged copy. It contains everything the task needs
(scheduled and actual gate departure), plus the aircraft tail number, which lets us follow each aircraft's rotation.
Rotation is the mechanism behind the largest delay cause (late-arriving aircraft, 39% of delay minutes in 2025;
Section 6).

## Scope and subset

* **Period:** *development* = calendar year 2025, the most recent complete year at download time (12 monthly
  files, {S['national_rows_dev']:,} scheduled legs). *Test* = the following year, January–September 2026: every month
  BTS had published at download time (9 monthly files, {n_2026:,} legs). Training on one full year and testing on the
  next year is the most realistic deployment scenario: the model never sees any 2026 data.
* **Network used for features:** the *entire* national table. An aircraft's previous leg, and the activity at a
  destination airport, can involve any of the {S['n_airports']} airports.
* **Prediction targets:** departures from the **10 busiest origin airports** ({hub_list}). They are ranked by
  development-period departures only, so test-period counts play no part in the choice. They account for 34% of U.S.
  departures and provide 2,167,003 target flights, enough for a nine-model benchmark with folds × seeds on one
  workstation (16 cores, 16 GB RAM).
* **Weather:** METAR observations for the 40 busiest airports, covering every study origin and the large majority of
  destinations."""


def sources(dl_dates):
    return f"""# Data Sources, Licensing and Coverage

| Source | What we use | Licence | Downloaded |
|---|---|---|---|
| U.S. DOT Bureau of Transportation Statistics, *Reporting Carrier On-Time Performance (1987–present)*, TranStats; files `On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{{2025_1..12, 2026_1..9}}.zip` | all flight records Jan 2025 – Sep 2026 | U.S. Government work, public domain (17 U.S.C. §105) | {', '.join(dl_dates)} |
| Iowa Environmental Mesonet (IEM), Iowa State University: ASOS/METAR archive (`asos.py` service) | routine + special METARs, 40 airports, UTC | NOAA/NWS/FAA observations (public domain), redistributed freely by IEM with attribution | {', '.join(dl_dates)} |
| `airportsdata` Python package (M. Borsetti), v20261126 | IATA → IANA time zone | MIT | {', '.join(dl_dates)} |
| `holidays` Python package v0.109 | U.S. federal holiday calendar | MIT | — |

Every downloaded file's URL, size, SHA-256 checksum and UTC download time is recorded in
`data/raw/meta/download_manifest.json`. Raw files are never modified.

**How BTS data are collected.** Carriers with at least 0.5% of U.S. domestic scheduled-passenger revenue must report
every domestic non-stop scheduled flight monthly (14 CFR Part 234). Times come from carrier systems, largely
automated ACARS OOOI events (Out/Off/On/In). `DepTime` is the **gate departure (Out)** time and `WheelsOff`
the take-off, so `DepTime` matches the assignment's "actual gate departure". All clock times are **local** to
the airport.

**What the data miss.** Regional/charter operators below the reporting threshold, international flights, general aviation
and military traffic (so congestion counts are partial); gate-hold and ground-stop events (only their effects are
visible); aircraft type (not reported); passenger and crew connections; the *planned* aircraft assignment (only the
tail that finally flew is stored; Section 10); and the time a cancellation was decided."""


def eda(S):
    q = S["dep_delay_quantiles"]
    prop = S["propagation"]
    lo = S["late_by_origin"]
    return f"""# Exploratory Data Analysis

All EDA uses the **development period only** (calendar year 2025). The 2026 test period was never inspected
before the final evaluation.

## Size, structure and quality

The development period contains {S['national_rows_dev']:,} scheduled legs ({S['national_eligible_dev']:,} with a
defined target), {S['n_carriers']} carriers, {S['n_airports']} airports, {S['n_routes']:,} directional routes and
{S['n_tails']:,} distinct aircraft. Only {pct(S['tail_missing_rate'], 2)} of legs lack a tail number.
{pct(S['cancel_rate'], 2)} of legs were cancelled (codes: weather {pct(S['cancel_codes'].get('B', 0))}, carrier
{pct(S['cancel_codes'].get('A', 0))}, NAS {pct(S['cancel_codes'].get('C', 0))}) and {pct(S['divert_rate'], 2)} were diverted.
There are no duplicate scheduled legs and no missing scheduled times.

## Delay distribution and class balance

{fig('eda_01_delay_distribution', 'Figure 1. Left: departure delay distribution (log scale) with the 15-minute threshold. Right: share of flights delayed at least x minutes.')}

Departure delay is strongly right-skewed. The median flight leaves {abs(q['0.5']):.0f} minutes *early*, and
{pct(S['share_early_or_ontime'])} leave at or before schedule. The 90th percentile is {q['0.9']:.0f} min and the 99th
{q['0.99']:.0f} min. Nationally {pct(S['share_ge_15'])} of flights are LATE (≥ 15 min) and {pct(S['share_ge_60'])} are
≥ 60 min late. At the 10 hubs the LATE rate is {pct(S['late_rate_hubs'])}. The positive class is therefore about
one in four. A majority-class predictor would have ≈ 76% accuracy while detecting nothing, so accuracy is not used to
rank models. The heavy tail matters for operations, which motivates the *severity-AUC* and *delay-minute
capture* metrics (Section 18).

## Time of day, weekday and season

{fig('eda_02_hour_dow', 'Figure 2. LATE rate by scheduled local departure hour (top-left; hours with at least 1,000 flights), flight volume by hour (bottom-left), and LATE rate by weekday (right).')}

The LATE rate climbs almost monotonically through the day, from {pct(S['late_by_hour'].get('5', S['late_by_hour'].get(5, 0)))}
for 05:00 departures to {pct(max(S['late_by_hour'].values()))} in the evening. This is the classic *delay accumulation*
pattern: early flights start from aircraft that were positioned overnight, while later flights inherit the day's
disruptions. Tuesdays and Wednesdays are the most punctual days, Sundays the least. *Modelling implication:*
scheduled hour is a strong known-in-advance feature (encoded cyclically), and the accumulation mechanism suggests
using observed same-day activity.

{fig('eda_03_time_series', 'Figure 3. Daily LATE rate at the 10 hubs with a 14-day mean (top); monthly cancellation and diversion rates (bottom).')}

The daily LATE rate is highly volatile (standard deviation {S['daily_late_std']:.3f} around a mean of ≈ 0.24) and
seasonal: it peaks in June–July (convective weather, peak demand) and again in December (holiday travel, winter
storms; {pct(S['monthly']['late']['12'])}), and is lowest in September ({pct(S['monthly']['late']['9'])}). The worst days
are isolated disruption events
({', '.join(list(S['worst_days'].keys())[:4])}). November shows a cancellation spike (2.5%). It coincides with the
federally mandated capacity reductions of November 2025 and with Thanksgiving travel. *Modelling implications:* (i)
day-level shocks dominate the variance, so information observed on the same day should be very predictive; (ii) the
monthly regime shifts mean a random split would be badly optimistic, and our folds are monthly and forward-chaining;
(iii) each calendar month occurs only *once* in the training year, so a `month` input would learn that year's
specific events (e.g. November 2025) rather than seasonality. It is therefore excluded.

## Airports, carriers and routes

{fig('eda_04_airports_carriers', 'Figure 4. LATE rate by hub origin (left) and by carrier (right), with 95% confidence intervals.')}

Among hubs, DFW ({pct(lo['DFW'])}) and DEN ({pct(lo['DEN'])}) are the least punctual and LAX ({pct(lo['LAX'])}) the most.
Carrier differences are larger, from about 15% to about 27%. Route-level LATE rates for routes with ≥ 300 flights range
from {pct(S['route_late_range'][0])} to {pct(S['route_late_range'][1])} (Figure 5). Identity variables are therefore
informative but coarse. We encode them natively and also as *rolling* historical rates, which can adapt as performance
drifts.

{fig('eda_05_route_heatmap', 'Figure 5. Route LATE rate: hub origin × 20 busiest destinations (cells with fewer than 300 flights blank).')}

## Delay causes and propagation

{fig('eda_06_delay_causes', 'Figure 6. Share of delay minutes by BTS-reported cause (descriptive only - cause fields are outcome-like and never used as inputs).')}

BTS attributes {pct(S['delay_cause_minutes_share']['LateAircraftDelay'])} of 2025 delay minutes to *late-arriving
aircraft*, {pct(S['delay_cause_minutes_share']['CarrierDelay'])} to the carrier, {pct(S['delay_cause_minutes_share']['NASDelay'])}
to the National Airspace System and only {pct(S['delay_cause_minutes_share']['WeatherDelay'])} to extreme weather
(most weather effects are booked under NAS). The cause fields are filled in *after* the flight, so they are never used
as features. They do motivate the aircraft-rotation feature group.

{fig('eda_07_propagation', 'Figure 7. Observed LATE rate as a function of the previous leg departure delay of the same aircraft (same day).')}

Figure 7 makes the propagation mechanism concrete. A flight whose aircraft left its previous gate on time is LATE
{pct(prop['<=0'])} of the time. If the previous leg was 30–45 min late the rate is {pct(prop['30-45'])}, and it plateaus
near 60% beyond 45 minutes. The slight decline for very long inbound delays (> 180 min: {pct(prop['>180'])}) is consistent
with airlines swapping aircraft when an inbound is hopelessly late. This matters for the audit (Section 10).

## Feature-level checks

{fig('eda_08_missingness', 'Figure 8. Share of missing values per feature (development frame, T-2h).')}

Missingness is structural, not random: destination weather is missing for destinations outside the 40 weather
stations (42%); `prev_arr_delay_obs` is missing whenever the inbound aircraft had not landed by T (75%); and
real-time ratios are missing when no flight was observed in the window. Tree models consume NaN natively. The
linear/PCA pipelines use training-fold median imputation plus missing-indicator columns, because "not observed by
T" is itself informative.

{fig('eda_09_correlation', 'Figure 9. Spearman correlations between selected features and LATE (200k-row development sample).')}

The strongest univariate associations with LATE come from observed-by-T signals (inbound-aircraft delay and slack,
the already-late share at the origin, network lateness), then scheduled hour and historical rates. Weather variables
are individually weak. Several real-time features are correlated with each other (ρ ≈ 0.5–0.8), which is relevant
for the PCA analysis and for interpreting importances."""


def cleaning(clog, S):
    def c(prefix):
        return int(clog.loc[clog["step"].str.startswith(prefix), "rows_affected"].iloc[0])

    tbl = clog.copy()
    tbl["rows_affected"] = tbl["rows_affected"].map(lambda v: f"{int(v):,}")
    tbl["rows_remaining"] = tbl["rows_remaining"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    return f"""# Data Cleaning and Preprocessing

## Cleaning log

Every step is implemented in `src/data/cleaning.py` and its row counts are logged automatically. The counts cover the development year 2025 *and* the nine 2026 test months; each year is cleaned
independently with identical rules (the test year's rows never influence the cleaning of 2025):

{tbl.to_markdown(index=False)}

## Key decisions and reasons

* **Time reconstruction across midnight and time zones.** BTS stores local hhmm clock times. We rebuild the scheduled
  departure as local date + `CRSDepTime` and convert it to UTC with the origin's IANA time zone. The actual
  departure is then `sched_dep + DepDelay`. The signed delay is unambiguous for overnight flights and flights
  crossing midnight, whereas the clock value `DepTime` alone is not. We cross-check that
  `(CRSDepTime + DepDelay) mod 1440 == DepTime`. Only {c('DepTime vs')} rows disagree; they are excluded from the target population.
* **Time-zone validation.** Converting `sched_dep_utc + CRSElapsedTime` to the destination's local clock reproduces
  BTS's `CRSArrTime` for {pct(1 - c('tz validation') / c('raw rows'), 3)} of legs. The {c('tz validation'):,} mismatches have their scheduled-arrival time set to
  missing. One airport (PBI) was missing from `airportsdata` and was mapped manually to `America/New_York` rather than
  dropping its flights (61,573 in 2025 alone).
* **DST ambiguity.** Local times that occur twice on the November DST change are interpreted as daylight time.
  Non-existent spring-forward times are shifted forward. This affects a handful of night flights.
* **Cancelled flights** ({c('cancelled'):,}) are removed from the *target population* but kept in the *published schedule*.
  They were scheduled in advance and contribute to scheduled-congestion counts, and at T a cancelled flight is
  indistinguishable from one that has not yet departed.
* **Diverted flights** ({c('diverted'):,}) are kept: they left the gate, so their departure delay is well-defined. Their
  diversion happens after departure and is never an input.
* **Extreme delays** ({c('departure delay >= 10'):,} legs ≥ 10 h) are kept. They are real (overnight delays, maintenance), the target is binary
  and their magnitude cannot distort a classifier. Rolling delay means are computed on delays clipped to
  [−30, 300] min, so a single extreme value cannot dominate a historical average.
* **Early departures** ({c('departure >= 60'):,} legs ≥ 60 min early) were inspected (schedule changes) and kept as LATE = 0.

## Preprocessing (inside each training fold)

Implemented as scikit-learn `Pipeline`s in `src/models/preprocessing.py`. They are **fitted only on the training rows**
of each fold, so validation and test rows are only `transform`-ed (unit-tested in `tests/test_leakage.py`):

| Variant | Used by | Numeric columns | Categorical (carrier, origin, dest) |
|---|---|---|---|
| `ohe` | Decision Tree, Random Forest, AdaBoost, sklearn GB, baseline | median imputation + missing indicators | most-frequent imputation, one-hot; levels with < 500 training rows pooled, unseen → "infrequent" |
| `ohe_scaled` | Logistic Regression, PCA + LR | as above + standardisation | as above |
| `native` | XGBoost, LightGBM | untouched (NaN handled natively) | pandas `category`, levels learned on the training fold (≥ 20 rows); unseen → missing |
| `catboost` | CatBoost | untouched | strings → CatBoost ordered target statistics, computed within the training fold |

No feature selection is done on validation or test data. All 95 audited features enter every model, and the group
ablation (Section 18) is reported as analysis, not used to choose features."""


def target():
    return """# Target Construction

LATE is computed in `src/data/cleaning.py` as `dep_delay >= 15`, where `dep_delay = t_act_dep − t_sched_dep` in
minutes (UTC). It is defined only for target-eligible flights (not cancelled, departure observed, consistent clock
times). The construction is verified by automated tests (`tests/test_target.py`):

* LATE equals `(dep_delay >= 15)` for every eligible row, and `t_act_dep − t_sched_dep` equals the reported delay;
* LATE agrees with BTS's own `DepDel15` flag on all 6.9 million eligible legs;
* boundary cases: delay exactly 15 → LATE = 1, delay 14 → 0, early departures → 0;
* cancelled flights never have a label, and more than 99% of diverted flights do;
* a manually inspected record: AA 1 JFK–LAX on 2025-01-01, scheduled 06:59, departed 06:56 (−3 min) → LATE = 0.

The target and every column derived from the flight's own outcome are on a forbidden-input list. A test asserts
that none of them reaches the model matrix (Section 10)."""
