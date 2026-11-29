# Abstract

We predict whether a scheduled U.S. domestic flight will leave the gate at least 15 minutes late (LATE), using only
information available at a checkpoint **T = 2 hours before scheduled departure**. Models are developed on the complete
2025 U.S. Bureau of Transportation Statistics (BTS) on-time records (7,001,619 scheduled legs,
14 carriers, 352 airports) and tested, frozen, on the *following year* (January–September
2026), with METAR weather observations for both. Predictions target departures from the 10 busiest U.S. airports
(2.17 million development flights). Features from six information groups are engineered strictly from data available at T:
schedule, static identity, historical delay rates, weather, real-time airport and network activity, and the rotation
of the assigned aircraft. They are verified by an automated *future-invariance* leakage test. Models are compared
under a single protocol: four forward-chaining monthly validation folds × three seeds, with hyper-parameters tuned on
two earlier, disjoint folds. The best validation model, **LightGBM**, reaches ROC-AUC
**0.838 ± 0.007** and PR-AUC
**0.706 ± 0.032**, against 0.500 and 0.217
for the majority baseline. On the untouched test period (from 2026-01-02, 1,748,813 flights,
LATE rate 25.7%), the pre-registered model refit on all development data scores ROC-AUC
**0.852** (95% day-block bootstrap CI 0.849–0.855)
and PR-AUC **0.756** (0.748–0.764).
The extra analyses show where the predictability comes from: how it grows as the checkpoint approaches departure
(T−24 h → T−30 min), which information groups carry the signal, how much delay an aircraft's scheduled turnaround
absorbs, and two operational metrics we propose (delay-minute capture and severity-AUC).

# Introduction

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
every table and figure in this report (`outputs/`).

# Problem Definition

**Unit of prediction.** One scheduled, non-cancelled departure from one of the 10 study airports.

**Target.** LATE = 1 if (actual gate departure time − scheduled departure time) ≥ 15
minutes, LATE = 0 otherwise. We keep the assignment's 15-minute threshold because it is the U.S. DOT's official
on-time definition (BTS `DepDel15`): it is operationally meaningful, and it allows a direct consistency check against the
BTS flag. Cancelled flights have no departure and are excluded. Diverted flights *did* leave the gate and are kept
(Section 7).

**Checkpoint.** The prediction for a flight scheduled to depart at time *s* is made at T = *s* − 2 h, floored to a
5-minute grid (flooring only moves T earlier, so it can only remove information). The horizon analysis
repeats the same pipeline at T = *s* − 24 h, 6 h, 1 h and 30 min.

**Task type.** Binary probabilistic classification under moderate imbalance (≈ 24% positives). It is evaluated with
ROC-AUC and PR-AUC (Average Precision), each reported as mean ± standard deviation across folds and seeds.

# Dataset Selection and Justification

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
  files, 7,001,619 scheduled legs). *Test* = the following year, January–September 2026: every month
  BTS had published at download time (9 monthly files, 5,298,998 legs). Training on one full year and testing on the
  next year is the most realistic deployment scenario: the model never sees any 2026 data.
* **Network used for features:** the *entire* national table. An aircraft's previous leg, and the activity at a
  destination airport, can involve any of the 352 airports.
* **Prediction targets:** departures from the **10 busiest origin airports** (ORD, DEN, DFW, ATL, PHX, CLT, LAX, LAS, SEA, MCO). They are ranked by
  development-period departures only, so test-period counts play no part in the choice. They account for 34% of U.S.
  departures and provide 2,167,003 target flights, enough for a nine-model benchmark with folds × seeds on one
  workstation (16 cores, 16 GB RAM).
* **Weather:** METAR observations for the 40 busiest airports, covering every study origin and the large majority of
  destinations.

# Data Sources, Licensing and Coverage

| Source | What we use | Licence | Downloaded |
|---|---|---|---|
| U.S. DOT Bureau of Transportation Statistics, *Reporting Carrier On-Time Performance (1987–present)*, TranStats; files `On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{2025_1..12, 2026_1..9}.zip` | all flight records Jan 2025 – Sep 2026 | U.S. Government work, public domain (17 U.S.C. §105) | 2026-11-26, 2026-11-27 |
| Iowa Environmental Mesonet (IEM), Iowa State University: ASOS/METAR archive (`asos.py` service) | routine + special METARs, 40 airports, UTC | NOAA/NWS/FAA observations (public domain), redistributed freely by IEM with attribution | 2026-11-26, 2026-11-27 |
| `airportsdata` Python package (M. Borsetti), v20261126 | IATA → IANA time zone | MIT | 2026-11-26, 2026-11-27 |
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
tail that finally flew is stored; Section 10); and the time a cancellation was decided.

# Exploratory Data Analysis

All EDA uses the **development period only** (calendar year 2025). The 2026 test period was never inspected
before the final evaluation.

## Size, structure and quality

The development period contains 7,001,619 scheduled legs (6,898,719 with a
defined target), 14 carriers, 352 airports, 6,938 directional routes and
6,133 distinct aircraft. Only 0.18% of legs lack a tail number.
1.47% of legs were cancelled (codes: weather 61.6%, carrier
20.5%, NAS 17.8%) and 0.28% were diverted.
There are no duplicate scheduled legs and no missing scheduled times.

## Delay distribution and class balance

![Figure 1. Left: departure delay distribution (log scale) with the 15-minute threshold. Right: share of flights delayed at least x minutes.](../outputs/figures/eda_01_delay_distribution.png)

Departure delay is strongly right-skewed. The median flight leaves 2 minutes *early*, and
62.1% leave at or before schedule. The 90th percentile is 48 min and the 99th
225 min. Nationally 21.7% of flights are LATE (≥ 15 min) and 8.0% are
≥ 60 min late. At the 10 hubs the LATE rate is 23.9%. The positive class is therefore about
one in four. A majority-class predictor would have ≈ 76% accuracy while detecting nothing, so accuracy is not used to
rank models. The heavy tail matters for operations, which motivates the *severity-AUC* and *delay-minute
capture* metrics (Section 18).

## Time of day, weekday and season

![Figure 2. LATE rate by scheduled local departure hour (top-left; hours with at least 1,000 flights), flight volume by hour (bottom-left), and LATE rate by weekday (right).](../outputs/figures/eda_02_hour_dow.png)

The LATE rate climbs almost monotonically through the day, from 7.2%
for 05:00 departures to 35.4% in the evening. This is the classic *delay accumulation*
pattern: early flights start from aircraft that were positioned overnight, while later flights inherit the day's
disruptions. Tuesdays and Wednesdays are the most punctual days, Sundays the least. *Modelling implication:*
scheduled hour is a strong known-in-advance feature (encoded cyclically), and the accumulation mechanism suggests
using observed same-day activity.

![Figure 3. Daily LATE rate at the 10 hubs with a 14-day mean (top); monthly cancellation and diversion rates (bottom).](../outputs/figures/eda_03_time_series.png)

The daily LATE rate is highly volatile (standard deviation 0.084 around a mean of ≈ 0.24) and
seasonal: it peaks in June–July (convective weather, peak demand) and again in December (holiday travel, winter
storms; 26.9%), and is lowest in September (16.5%). The worst days
are isolated disruption events
(2025-11-30, 2025-12-07, 2025-12-28, 2025-03-16). November shows a cancellation spike (2.5%). It coincides with the
federally mandated capacity reductions of November 2025 and with Thanksgiving travel. *Modelling implications:* (i)
day-level shocks dominate the variance, so information observed on the same day should be very predictive; (ii) the
monthly regime shifts mean a random split would be badly optimistic, and our folds are monthly and forward-chaining;
(iii) each calendar month occurs only *once* in the training year, so a `month` input would learn that year's
specific events (e.g. November 2025) rather than seasonality. It is therefore excluded.

## Airports, carriers and routes

![Figure 4. LATE rate by hub origin (left) and by carrier (right), with 95% confidence intervals.](../outputs/figures/eda_04_airports_carriers.png)

Among hubs, DFW (28.6%) and DEN (25.6%) are the least punctual and LAX (18.1%) the most.
Carrier differences are larger, from about 15% to about 27%. Route-level LATE rates for routes with ≥ 300 flights range
from 10.7% to 36.3% (Figure 5). Identity variables are therefore
informative but coarse. We encode them natively and also as *rolling* historical rates, which can adapt as performance
drifts.

![Figure 5. Route LATE rate: hub origin × 20 busiest destinations (cells with fewer than 300 flights blank).](../outputs/figures/eda_05_route_heatmap.png)

## Delay causes and propagation

![Figure 6. Share of delay minutes by BTS-reported cause (descriptive only - cause fields are outcome-like and never used as inputs).](../outputs/figures/eda_06_delay_causes.png)

BTS attributes 39.2% of 2025 delay minutes to *late-arriving
aircraft*, 32.5% to the carrier, 21.9%
to the National Airspace System and only 6.3% to extreme weather
(most weather effects are booked under NAS). The cause fields are filled in *after* the flight, so they are never used
as features. They do motivate the aircraft-rotation feature group.

![Figure 7. Observed LATE rate as a function of the previous leg departure delay of the same aircraft (same day).](../outputs/figures/eda_07_propagation.png)

Figure 7 makes the propagation mechanism concrete. A flight whose aircraft left its previous gate on time is LATE
12.1% of the time. If the previous leg was 30–45 min late the rate is 53.3%, and it plateaus
near 60% beyond 45 minutes. The slight decline for very long inbound delays (> 180 min: 56.8%) is consistent
with airlines swapping aircraft when an inbound is hopelessly late. This matters for the audit (Section 10).

## Feature-level checks

![Figure 8. Share of missing values per feature (development frame, T-2h).](../outputs/figures/eda_08_missingness.png)

Missingness is structural, not random: destination weather is missing for destinations outside the 40 weather
stations (42%); `prev_arr_delay_obs` is missing whenever the inbound aircraft had not landed by T (75%); and
real-time ratios are missing when no flight was observed in the window. Tree models consume NaN natively. The
linear/PCA pipelines use training-fold median imputation plus missing-indicator columns, because "not observed by
T" is itself informative.

![Figure 9. Spearman correlations between selected features and LATE (200k-row development sample).](../outputs/figures/eda_09_correlation.png)

The strongest univariate associations with LATE come from observed-by-T signals (inbound-aircraft delay and slack,
the already-late share at the origin, network lateness), then scheduled hour and historical rates. Weather variables
are individually weak. Several real-time features are correlated with each other (ρ ≈ 0.5–0.8), which is relevant
for the PCA analysis and for interpreting importances.

# Data Cleaning and Preprocessing

## Cleaning log

Every step is implemented in `src/data/cleaning.py` and its row counts are logged automatically. The counts cover the development year 2025 *and* the nine 2026 test months; each year is cleaned
independently with identical rules (the test year's rows never influence the cleaning of 2025):

| step                                             |   rows_affected |   rows_remaining | action              | reason                                                            |
|:-------------------------------------------------|----------------:|-----------------:|:--------------------|:------------------------------------------------------------------|
| raw rows (monthly files)                         |      12,300,617 |       12,300,617 | load                | all reporting-carrier flights                                     |
| duplicate scheduled legs                         |               0 |       12,300,617 | drop                | same date/carrier/flight/route/CRS time                           |
| invalid/missing scheduled departure              |               0 |       12,300,617 | drop                | cannot define T or target                                         |
| airport without time zone                        |               0 |       12,300,617 | drop                | cannot convert to UTC []                                          |
| tz validation: sched arr clock mismatch (>1 min) |             380 |                  | flag                | sched-arr times of these rows set NaN                             |
| DepTime vs CRSDepTime+DepDelay inconsistent      |              66 |                  | flag                | excluded from target population                                   |
| not cancelled but missing DepDelay               |               0 |                  | flag                | no observed departure; excluded from target population            |
| cancelled flights                                |         211,665 |                  | exclude from target | no departure exists (assignment rule); kept in published schedule |
| diverted flights                                 |          37,010 |                  | keep in target      | left the gate; departure delay well-defined                       |
| departure delay >= 10 h (extreme)                |          19,214 |                  | keep                | genuine long delays; target is binary                             |
| departure >= 60 min early                        |               7 |                  | keep (inspected)    | rare schedule changes; LATE=0                                     |
| target-eligible flights (national)               |      12,088,886 |                  | keep                | LATE defined                                                      |

## Key decisions and reasons

* **Time reconstruction across midnight and time zones.** BTS stores local hhmm clock times. We rebuild the scheduled
  departure as local date + `CRSDepTime` and convert it to UTC with the origin's IANA time zone. The actual
  departure is then `sched_dep + DepDelay`. The signed delay is unambiguous for overnight flights and flights
  crossing midnight, whereas the clock value `DepTime` alone is not. We cross-check that
  `(CRSDepTime + DepDelay) mod 1440 == DepTime`. Only 66 rows disagree; they are excluded from the target population.
* **Time-zone validation.** Converting `sched_dep_utc + CRSElapsedTime` to the destination's local clock reproduces
  BTS's `CRSArrTime` for 99.997% of legs. The 380 mismatches have their scheduled-arrival time set to
  missing. One airport (PBI) was missing from `airportsdata` and was mapped manually to `America/New_York` rather than
  dropping its flights (61,573 in 2025 alone).
* **DST ambiguity.** Local times that occur twice on the November DST change are interpreted as daylight time.
  Non-existent spring-forward times are shifted forward. This affects a handful of night flights.
* **Cancelled flights** (211,665) are removed from the *target population* but kept in the *published schedule*.
  They were scheduled in advance and contribute to scheduled-congestion counts, and at T a cancelled flight is
  indistinguishable from one that has not yet departed.
* **Diverted flights** (37,010) are kept: they left the gate, so their departure delay is well-defined. Their
  diversion happens after departure and is never an input.
* **Extreme delays** (19,214 legs ≥ 10 h) are kept. They are real (overnight delays, maintenance), the target is binary
  and their magnitude cannot distort a classifier. Rolling delay means are computed on delays clipped to
  [−30, 300] min, so a single extreme value cannot dominate a historical average.
* **Early departures** (7 legs ≥ 60 min early) were inspected (schedule changes) and kept as LATE = 0.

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
ablation (Section 18) is reported as analysis, not used to choose features.

# Target Construction

LATE is computed in `src/data/cleaning.py` as `dep_delay >= 15`, where `dep_delay = t_act_dep − t_sched_dep` in
minutes (UTC). It is defined only for target-eligible flights (not cancelled, departure observed, consistent clock
times). The construction is verified by automated tests (`tests/test_target.py`):

* LATE equals `(dep_delay >= 15)` for every eligible row, and `t_act_dep − t_sched_dep` equals the reported delay;
* LATE agrees with BTS's own `DepDel15` flag on all 6.9 million eligible legs;
* boundary cases: delay exactly 15 → LATE = 1, delay 14 → 0, early departures → 0;
* cancelled flights never have a label, and more than 99% of diverted flights do;
* a manually inspected record: AA 1 JFK–LAX on 2025-01-01, scheduled 06:59, departed 06:56 (−3 min) → LATE = 0.

The target and every column derived from the flight's own outcome are on a forbidden-input list. A test asserts
that none of them reaches the model matrix (Section 10).

# Prediction Checkpoint and Information Availability

## Choice of T = 2 h before scheduled departure

We choose **T = s − 2 h** as the primary checkpoint for three reasons:

1. **Operational value.** Two hours is roughly when an airline operations-control centre can still act cheaply:
   swap aircraft or crews, re-sequence gates, pre-board, or warn connecting passengers. Most passengers have not yet
   left for the airport.
2. **Information is genuinely available.** By then the assigned aircraft is usually airborne on, or
   boarding for, its previous leg. The morning's operational state at the airport and across the network is observed,
   and recent METARs are published.
3. **It is not trivial.** At 30 minutes the inbound aircraft has typically landed (or obviously not), which makes the
   problem much easier but operationally less useful. The horizon analysis quantifies this trade-off.

## What becomes known between checkpoints

| Information | T−24 h | T−6 h | T−2 h | T−1 h | T−30 m |
|---|---|---|---|---|---|
| Schedule, calendar, route, carrier, planned rotation | ✓ | ✓ | ✓ | ✓ | ✓ |
| Historical rates up to the previous full UTC day | partly (day before) | ✓ | ✓ | ✓ | ✓ |
| Same-day airport/network delays already observed | little | morning | most of the day so far | more | more |
| Inbound aircraft has departed its previous gate | rarely | sometimes | often | mostly | almost always |
| Inbound aircraft has arrived | rarely | rarely | sometimes | often | mostly |
| Current METAR at origin/destination | 24 h old | 6 h old | 2 h old | 1 h old | 30 min old |

The same code, folds, seeds and model are used at every checkpoint. Only `hours_before` changes.

# Feature Audit and Leakage Prevention

## Rules

The assignment's checkpoint rule is applied column by column. Ambiguous information is treated as unavailable unless
we can justify it. Every model input belongs to exactly one category:

* **known-in-advance**: part of the published schedule of the flight itself;
* **static**: identity of carrier or airport;
* **observed-by-T**: an event or observation timestamped at or before T. This covers other flights' departures
  and arrivals whose actual time ≤ T, METARs with valid time ≤ T − 10 min (publication latency), and daily
  statistics of complete UTC days before T's day;
* **outcome-like**: anything about this flight's own departure, taxi, arrival or delay causes, and anything after T.
  These columns are **never** used as inputs.

## Raw-column audit (BTS, 110 columns)

| raw_column(s)                                                              | category         | use                                           | justification                                                                                                                                                                                             |
|:---------------------------------------------------------------------------|:-----------------|:----------------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Year / Quarter / Month / DayofMonth / FlightDate                           | known-in-advance | derived only                                  | Calendar date of the scheduled flight; Month not used as input (single year: December never seen in training).                                                                                            |
| DayOfWeek                                                                  | known-in-advance | used (day_of_week)                            | Calendar property of the scheduled date.                                                                                                                                                                  |
| Reporting_Airline / DOT_ID / IATA_CODE_Reporting_Airline                   | static           | used (carrier)                                | Operating carrier identity.                                                                                                                                                                               |
| Tail_Number                                                                | known-in-advance | used for aircraft-rotation keys only          | Aircraft assigned to the leg; assumed published by T (rotation plans exist day-ahead). AMBIGUOUS: BTS stores the tail that finally operated - same-day swaps after T could leak; quantified via ablation. |
| Flight_Number_Reporting_Airline                                            | known-in-advance | used as key (history)                         | Marketing flight number in the schedule.                                                                                                                                                                  |
| Origin* / Dest* (IDs, city, state, WAC)                                    | static           | used (origin, dest)                           | Airport identity; IDs/cities redundant.                                                                                                                                                                   |
| CRSDepTime                                                                 | known-in-advance | used                                          | Scheduled departure (local); defines T and the target.                                                                                                                                                    |
| CRSArrTime                                                                 | known-in-advance | used (validation, sched arrival)              | Scheduled arrival (local).                                                                                                                                                                                |
| CRSElapsedTime                                                             | known-in-advance | used                                          | Scheduled block time.                                                                                                                                                                                     |
| Distance / DistanceGroup                                                   | known-in-advance | used (distance)                               | Great-circle distance of the scheduled route.                                                                                                                                                             |
| DepTimeBlk / ArrTimeBlk                                                    | known-in-advance | not used                                      | Redundant hourly bins of the scheduled times.                                                                                                                                                             |
| DepTime                                                                    | outcome-like     | target only                                   | Actual gate departure of this flight - defines the label.                                                                                                                                                 |
| DepDelay / DepDelayMinutes / DepDel15 / DepartureDelayGroups               | outcome-like     | target only                                   | Own departure delay = the label.                                                                                                                                                                          |
| TaxiOut / WheelsOff                                                        | outcome-like     | never                                         | Own post-pushback events (after departure).                                                                                                                                                               |
| WheelsOn / TaxiIn / ArrTime / ArrDelay* / ArrDel15 / ArrivalDelayGroups    | outcome-like     | own: never; other flights: observed-by-T only | Own arrival is after departure; arrivals of *other* flights used only if before T.                                                                                                                        |
| Cancelled / CancellationCode                                               | outcome-like     | population filter only                        | Cancellation decision time unknown; cancelled legs excluded from target, kept in schedule counts.                                                                                                         |
| Diverted / Div* (35 columns)                                               | outcome-like     | population note only                          | Happens after departure.                                                                                                                                                                                  |
| ActualElapsedTime / AirTime                                                | outcome-like     | never                                         | Own post-departure durations.                                                                                                                                                                             |
| CarrierDelay / WeatherDelay / NASDelay / SecurityDelay / LateAircraftDelay | outcome-like     | never                                         | Delay-cause attribution, reported after the flight.                                                                                                                                                       |
| FirstDepTime / TotalAddGTime / LongestAddGTime                             | outcome-like     | never                                         | Gate-return events after pushback.                                                                                                                                                                        |
| Flights                                                                    | static           | not used                                      | Always 1.                                                                                                                                                                                                 |

## Engineered-feature audit summary

| group    | category         |   features |
|:---------|:-----------------|-----------:|
| aircraft | known-in-advance |          5 |
| aircraft | observed-by-T    |          7 |
| history  | observed-by-T    |         20 |
| realtime | observed-by-T    |         13 |
| schedule | known-in-advance |         15 |
| static   | static           |          3 |
| weather  | observed-by-T    |         32 |

The complete one-line justification for each of the 95 model inputs is in Appendix A.

## Ambiguous decisions

* **Tail number (aircraft assignment): the main residual risk.** Airlines build aircraft rotations in advance, and
  at T−2 h the aircraft for a flight is normally assigned and already flying its previous leg, so we treat the
  tail as known at T. However, BTS stores the tail that *finally* flew. If the airline swapped aircraft *after* T
  (typically because the planned inbound aircraft was running late), the recorded previous leg is the replacement
  aircraft's, which is usually on time. A model using the true plan known at T would have predicted LATE for such a
  flight that then departed on time. The recorded tail therefore biases the evaluation **optimistically** for
  swapped flights. The share of flights with a post-T swap is not observable in BTS data (industry figures suggest a
  small single-digit percentage). We bound the effect empirically: the same model without any rotation feature does
  not depend on the tail at all, and gives a strict lower bound (Section 18B). All rotation features only use the
  previous legs' *observed-by-T* times. A production system should key rotation features on the rotation plan as
  known at T.
* **Cancelled legs in congestion counts.** A leg cancelled before T would, in reality, already be known as
  cancelled. Counting it as "scheduled" and "not yet departed" is conservative (no cancellation timing is used).
* **"Already-late" counts.** A flight scheduled at *s* ≤ T − 15 min whose departure has not been observed by T is
  known to be LATE at T. We use exactly this observable status, and never its eventual delay.
* **Historical rates** use only *complete* UTC days strictly before the day of T. Every departure counted therefore
  happened before T, even for red-eye flights and early-morning checkpoints.
* **Month / week-of-year** are known in advance but excluded. With a single training year, each month is observed
  once, so these encodings would memorise 2025-specific episodes (e.g. the November 2025 capacity cuts) and transfer
  them to 2026. Seasonality enters instead through the rolling historical rates.

## Automated leakage tests

`tests/test_leakage.py` and `tests/test_features.py` (all passing):

1. **Forbidden-column check.** None of the 30 outcome-like or identifier columns (e.g. `DepDelay`, `DepTime`,
   `TaxiOut`, `ArrDelay`, delay causes, `Cancelled`, `LATE`) is a model input. Every input must have an audit entry, or
   the feature code raises an error.
2. **Future-invariance test (end-to-end).** Choose a cut time C. Replace *every* event after C with different but
   consistent values (departures and arrivals moved to random later times, delays and labels recomputed, weather after
   C − 10 min randomised). Rebuild all features. For every flight with T ≤ C the 95 features must be
   **bit-for-bit identical**. This passes at T−24 h, T−2 h and T−30 min. As a power check, the target flights' own
   outcomes and later flights' features *do* change. *Scope:* the test corrupts event *times and outcomes*, not the
   tail assignment itself, so it cannot detect the recorded-vs-planned aircraft issue discussed above.
3. **Negative control.** A deliberately planted leak (the flight's own delay disguised as a schedule field) is
   detected by the same test.
4. **Window primitive.** The exact half-open window `(lo, hi]` used by every real-time and historical feature is
   checked against brute force on random data.
5. **Fold-local preprocessing.** Imputation medians and scaling statistics equal those of the training rows. Unseen
   categories in later data are mapped to missing or infrequent and never refit.
6. **Test protection.** The loader for the test period refuses to run unless called from `run_final_test.py`, and
   that script refuses to run a second time (lock file).

# Feature Engineering

Features are computed by `src/features/engineering.py` from the national table at each flight's own checkpoint T.
They use one primitive, `KeyedWindow` (`src/features/historical_features.py`): events are packed into a sorted
`(key, time)` code with cumulative sums, so "sum over events with this key and lo < time ≤ hi" is two binary
searches. The computation is exact and vectorised (2.2 million flights × 95 features in about 2.5 minutes), and it
cannot see outside its window.

| Group | # | Examples | Category |
|---|---|---|---|
| Schedule & calendar | 15 | cyclic departure time, weekday, days to nearest federal holiday, scheduled block time, distance, *scheduled speed* (schedule padding), scheduled departures/arrivals at origin and destination within ±30 min, carrier share of the origin bank | known-in-advance |
| Static identity | 3 | carrier, origin, destination (native categorical / one-hot) | static |
| Historical rates | 20 | LATE rate and mean delay over the previous 1/7/28 complete days for origin, carrier×origin, carrier, route, flight number, origin×hour, departures from the destination airport, this aircraft | observed-by-T |
| Weather | 32 | origin & destination METAR: visibility, ceiling, wind, gust, precipitation, FAA flight category, thunderstorm/snow/freezing/fog flags, 3-hour trailing worst values, observation age | observed-by-T |
| Real-time airport/network | 13 | departures and their late share/mean delay at origin and destination in (T−60, T]; carrier and national late share in (T−60, T]; *already-late* share and count of origin flights scheduled in (T−120, T−15]; arrivals and arrival delay at origin | observed-by-T |
| Aircraft rotation | 12 | scheduled turnaround, legs flown earlier, chain consistency; whether the inbound leg has departed/arrived by T, its delay if observed or else its observable lower bound max(0, T − sched); projected inbound slack; delay two legs back | known-in-advance + observed-by-T |

Design notes:

* **Lower bounds instead of missing values.** If the inbound aircraft was scheduled to leave before T but has not, we
  know it is at least T − s minutes late. `prev_dep_delay_est` uses this censored-but-observable value, and
  `inbound_slack_est` projects the inbound arrival from it.
* **Cyclical encodings** for clock time and weekday avoid artificial discontinuities at midnight and on Sunday→Monday.
* **Counts with rates.** Historical rates come with their sample sizes (e.g. `hist_route_n_28d`), so trees can
  discount rates computed from few flights instead of using hand-tuned smoothing.
* **Same frame at every checkpoint.** Only T moves, so the horizon comparison isolates the effect of information
  timing.
* **Chunked construction (bounded memory).** The 2025 + 2026 national table has 12.3 million legs. Target flights are
  processed in chunks (2025 as one chunk, 2026 by quarter), each with all national legs from 62 days before to 2 days
  after the chunk. A unit test asserts that a chunk built this way gives *bit-identical* features to a build on a much
  larger window.
* **Two defects found by that test and fixed before any final number was computed.** (i) `tail_legs_prior_18h` excluded
  the flight itself with a window end of `t − 10⁻⁶` minutes. In the packed `key × 10⁷ + time` code (≈ 6 × 10¹⁰ for tail
  keys) that epsilon is below float64 resolution, so self-exclusion silently depended on the tail's code number. The
  bound is now `t − 0.5` (all times are whole minutes), and `KeyedWindow.query` now rejects bounds that are not
  multiples of half a minute. (ii) 38 METAR timestamps in 2025 carry two different reports. De-duplication now keeps
  the last report deterministically (stable sort); before, an unstable sort chose one arbitrarily (≈ 90 flights
  affected). After the fix, `scripts/verify_rebuild.py` confirms that every 2025 flight id is unchanged and that no other
  feature changed. The whole benchmark and every analysis in this report were then re-run on the corrected features.
  Hyper-parameters were not re-tuned; they had been selected with the defective feature on the tuning folds.

# Temporal Hold-out and Validation Design

![Figure 10. Split design: expanding training windows, one gap day before every validation month, tuning folds (Jun, Jul) disjoint from evaluation folds (Aug-Nov), and the final 2026 test period after a gap day.](../outputs/figures/x00_split_timeline.png)

| Fold   | Role           | Train window            | Gap day    | Validation window       |   Train flights |   Validation flights | Val. LATE rate   |
|:-------|:---------------|:------------------------|:-----------|:------------------------|----------------:|---------------------:|:-----------------|
| T1     | tuning         | 2025-01-29 – 2025-05-30 | 2025-05-31 | 2025-06-01 – 2025-06-30 |         779,126 |              204,078 | 31.1%            |
| T2     | tuning         | 2025-01-29 – 2025-06-29 | 2025-06-30 | 2025-07-01 – 2025-07-31 |         982,442 |              208,645 | 32.0%            |
| F1     | evaluation     | 2025-01-29 – 2025-07-30 | 2025-07-31 | 2025-08-01 – 2025-08-31 |       1,191,167 |              200,280 | 26.1%            |
| F2     | evaluation     | 2025-01-29 – 2025-08-30 | 2025-08-31 | 2025-09-01 – 2025-09-30 |       1,392,399 |              190,284 | 18.5%            |
| F3     | evaluation     | 2025-01-29 – 2025-09-29 | 2025-09-30 | 2025-10-01 – 2025-10-31 |       1,582,697 |              204,419 | 21.2%            |
| F4     | evaluation     | 2025-01-29 – 2025-10-30 | 2025-10-31 | 2025-11-01 – 2025-11-30 |       1,787,442 |              187,363 | 21.2%            |
| TEST   | final hold-out | 2025-01-29 – 2025-12-31 | 2026-01-01 | 2026-01-02 – 2026-09-30 |       2,173,909 |            1,748,813 | 25.7%            |

* **Final hold-out.** The test period is **2026-01-02 to 2026-09-30** (local scheduled
  date), **1,748,813 flights**, LATE rate 25.7%. Development data end on 2025-12-31, and
  **2026-01-01 is a full gap day** that is excluded from every split. The modelling frame
  contains no row dated on the gap day (asserted in `tests/test_temporal_split.py`). The gap keeps flights of the last
  development day, including late-night and overnight departures, apart from flights of the first test day. The test
  period is the **next year** after the development year, as far as published (nine months). The model is trained on
  all of 2025 and frozen, so the test measures exactly what a deployment would see: winter, spring and summer
  operations of a year the model has never seen. It also allows a *model-ageing* analysis (Section 20).
* **Forward-chaining folds.** Each fold trains on all development days from 2025-01-29 up to the day
  before its gap day, skips one day, and validates on the next calendar month. The training windows expand, so every
  validation month is strictly in the future of its training data.
* **Tuning vs. evaluation folds.** Hyper-parameters are chosen on **T1 (June)** and **T2 (July)** only. The
  benchmark is then measured on **F1–F4 (August–November)**, which played no role in tuning. This removes the
  optimistic bias of selecting and scoring on the same folds.
* **Warm-up.** Modelling starts on 2025-01-29, so the 28-day historical windows are fully populated.
* **Seeds.** Each evaluation fold is run with seeds {0, 1, 2}. A seed controls the training-row subsample and the
  learner's internal randomness. Results are reported as mean ± standard deviation over the **12 runs (4 folds × 3
  seeds)**. The fold-to-fold and seed-to-seed spreads are separated in Section 18 (they are not independent temporal
  replicates).
* **Training-row budget.** All models train on the same 100,000 rows sampled uniformly from
  the fold's training window (50,000 for tuning). sklearn's exact-split
  `GradientBoostingClassifier` and `AdaBoostClassifier` are single-threaded and would otherwise need many hours per fit.
  The learning-curve analysis (Section 18) measures what this budget costs. The production model is refit on all
  2,173,909 development flights.
* **Test protection.** The test period was used once, after the model choice and decision threshold had been written
  to `selected_model.json` and `threshold_selection.json` (with timestamps and a hash).

# Model Methodology

All models share one interface (`src/models/base.py`): a preprocessing variant plus a scikit-learn-compatible
estimator inside a `Pipeline`, trained and scored by the same function (`src/models/evaluation.py`).

| # | Model | Library | Notes |
|---|---|---|---|
| 1 | Majority-class baseline | `DummyClassifier(strategy="prior")` | always predicts on-time; constant probability → ROC-AUC 0.5, PR-AUC = prevalence |
| 2 | Decision Tree | scikit-learn CART | pre-pruning (depth, leaf size) and cost-complexity post-pruning tuned |
| 3 | Random Forest | scikit-learn | bagged trees with feature subsampling, class weighting tuned |
| 4a | Logistic Regression | scikit-learn | L2, standardised inputs: the "classifier without PCA" |
| 4b | PCA + Logistic Regression | scikit-learn | identical LR after PCA fitted on the training fold |
| 5 | AdaBoost | scikit-learn | SAMME with shallow tree base learners |
| 6 | Gradient Boosting | scikit-learn `GradientBoostingClassifier` | exact-split, stochastic GB |
| 7 | XGBoost | `xgboost` 3.4 | `hist` trees, native categorical splits, NaN-aware |
| 8 | LightGBM | `lightgbm` 4.7 | leaf-wise growth, native categoricals |
| 9 | CatBoost | `catboost` 1.2 | ordered boosting, ordered target statistics for categoricals |

**Why logistic regression for the PCA comparison.** PCA is a linear, variance-based rotation. Pairing it with a
linear classifier asks a clean question: does compressing the standardised feature space into fewer orthogonal
directions help or hurt *the same* model? With trees, PCA mostly destroys axis-aligned split structure, which confounds
the comparison. The PCA arm reuses the tuned LR hyper-parameters, so the only difference is the PCA step.

**Metrics.** ROC-AUC. PR-AUC computed as **Average Precision**,
AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ over score thresholds (step-wise, no interpolation; `sklearn.metrics.average_precision_score`).
A constant scorer has AP equal to the positive rate, so we also report the AP lift (AP / prevalence). Further metrics:
Brier score and log loss (probability quality); accuracy, precision, recall, F1 and balanced accuracy at threshold 0.5;
and the same at a fixed **alert budget**, where the top-k% riskiest flights are flagged and k equals the training-window
LATE rate. The budget rule needs no labels and makes models with different calibration comparable.

# Hyper-parameter Tuning

**Strategy.** Random search over discrete grids (`scripts/run_tuning.py`; search spaces in `src/models/*.py`). The
default configuration is always trial 0. Budgets are proportional to cost: Decision Tree 30 trials; XGBoost and
LightGBM 16; Random Forest 12; AdaBoost, sklearn GB and CatBoost 10; Logistic Regression a full 5 × 2 grid over C and
class weighting. PCA reuses the tuned LR and searches the number of components (10 values). Each trial is trained on
50,000 rows from the tuning fold's training window and scored on June (T1) and July (T2). The criterion is
**mean PR-AUC**, with ties broken by ROC-AUC. PR-AUC is preferred because it focuses on the minority LATE class.
The number of boosting rounds is a tuned hyper-parameter rather than early-stopped on validation data, so validation
labels never steer the fitting.

| Model                        |   Trials |   Best tuning PR-AUC |   Worst |   Default config PR-AUC |
|:-----------------------------|---------:|---------------------:|--------:|------------------------:|
| Decision Tree                |       30 |               0.7441 |  0.6901 |                  0.7441 |
| Random Forest                |       12 |               0.783  |  0.7473 |                  0.7692 |
| Logistic Regression (no PCA) |       10 |               0.6722 |  0.6646 |                  0.6646 |
| PCA + Logistic Regression    |       10 |               0.6691 |  0.5659 |                  0.5659 |
| AdaBoost                     |       10 |               0.7719 |  0.7381 |                  0.764  |
| Gradient Boosting (sklearn)  |       10 |               0.7856 |  0.77   |                  0.7856 |
| XGBoost                      |       16 |               0.7883 |  0.7568 |                  0.776  |
| LightGBM                     |       16 |               0.7879 |  0.7733 |                  0.7819 |
| CatBoost                     |       10 |               0.7882 |  0.7803 |                  0.7862 |

| Model                        | Selected hyper-parameters                                                                                                                                                            |
|:-----------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Decision Tree                | max_depth=8, min_samples_leaf=100, criterion=gini, ccp_alpha=0.0, class_weight=None                                                                                                  |
| Random Forest                | n_estimators=200, max_depth=14, max_features=0.5, min_samples_leaf=20, class_weight=balanced_subsample, max_samples=None                                                             |
| Logistic Regression (no PCA) | C=10.0, class_weight=None                                                                                                                                                            |
| PCA + Logistic Regression    | C=10.0, class_weight=None, n_components=0.99                                                                                                                                         |
| AdaBoost                     | base_depth=3, n_estimators=100, learning_rate=0.1, base_min_leaf=200                                                                                                                 |
| Gradient Boosting (sklearn)  | n_estimators=200, learning_rate=0.1, max_depth=4, subsample=0.8, min_samples_leaf=50, max_features=None                                                                              |
| XGBoost                      | n_estimators=300, learning_rate=0.02, max_depth=8, subsample=1.0, colsample_bytree=0.5, min_child_weight=20, reg_lambda=0.5, reg_alpha=2.0, scale_pos_weight=3.0                     |
| LightGBM                     | n_estimators=800, learning_rate=0.02, num_leaves=31, min_child_samples=200, subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, is_unbalance=False, cat_smooth=10 |
| CatBoost                     | iterations=400, learning_rate=0.03, depth=8, l2_leaf_reg=1.0, auto_class_weights=None, border_count=254                                                                              |

**Decision-tree depth and pruning.** Figure 11 justifies the tree's configuration. With the tuned leaf size, training
AUC rises monotonically with depth, while validation AUC peaks at depth 8
(0.822) and then slowly declines: the textbook bias-variance trade-off. Depth 8 is exactly
the value chosen by the random search. A fully grown tree (no depth limit, leaf size 1) has 5,022
leaves, a training AUC of 1.000 and a validation AUC of only 0.679: severe
overfitting. Minimal cost-complexity pruning of that tree removes the overfitting. The best α = 0.0002
keeps just 48 leaves and reaches validation AUC 0.821, almost the same as the
depth-limited tree. Larger α underfits. Both forms of pruning therefore arrive at the same capacity (a few dozen to a few
hundred leaves). We keep the tuned depth-8 / leaf-100 tree, which has the marginally higher validation score; the
pruned 47-leaf tree is the interpretable alternative.

![Figure 11. Decision tree: training vs. validation ROC-AUC against max_depth (left) and against the cost-complexity parameter of a fully grown tree (right; labels = number of leaves). Tuning fold T2.](../outputs/figures/m01_decision_tree_depth_pruning.png)

# PCA and Explained Variance

![Figure 12. Left: cumulative explained variance of the standardised design matrix (fold F4 training rows). Right: tuning-fold PR-AUC of PCA(k) + logistic regression vs. the same logistic regression without PCA.](../outputs/figures/m02_pca_explained_variance.png)

After imputation, missing indicators and one-hot encoding, the linear models see **233 standardised
inputs**. The spectrum is flat: the first component explains only 10.8%, and reaching 80/90/95/99% of the
variance needs 35/53/70/105 components. The leading components are revealing.
PC1 loads almost entirely on the block of *origin-weather missing indicators*
(`missingindicator_wx_origin_temp_f`, `missingindicator_wx_origin_wx_freezing`, …), and PC2 on the *destination-weather missing
indicators* (`missingindicator_wx_dest_obs_age_min`, …). These are large groups of perfectly co-varying binary columns, so they
dominate the variance. Only PC3 is the "same-day disruption" direction
(hist_origin_hour_late_rate_28d, origin_late_known_n_120m, network_late_frac_obs_60m, origin_late_known_frac_120m). The directions PCA keeps first are therefore about *missingness of
weather data*, not about delays.

Varying the number of retained components (Figure 12, right) shows that predictive performance rises steadily with k,
and the best setting is the largest one tried (n_components = 0.99). Any real compression costs accuracy. On the
evaluation folds, PCA + LR scores ROC-AUC 0.7856 ± 0.0076 and PR-AUC
0.5573 ± 0.0409, against 0.7871 ± 0.0072 and
0.5608 ± 0.0401 for LR without PCA.

**Interpretation.** PCA ranks directions by *variance*, not by *relevance to LATE*. Many weak, independent signals
(weather flags, rare categories, missing indicators) each carry little variance but some predictive information, and
they are the first to be discarded. Regularised logistic regression already handles the correlated real-time features
through its L2 penalty. PCA therefore reduces dimensionality only by giving up information, and it brings no
generalisation benefit here. It does bring faster fitting and decorrelated inputs. Both linear models trail the tree
ensembles by a wide margin, which shows that the signal is strongly non-linear (thresholds on inbound delay,
interactions between slack and delay).

# Benchmark Results

Validation results on the four evaluation folds (August–November 2025), 4 folds × 3 seeds = 12 runs per model, with an
identical protocol for every model. Mean ± standard deviation across the 12 runs. "@0.5" metrics use the default
threshold. "@budget" flags the top-k% riskiest flights (k = training LATE rate). Fit and predict times are wall-clock
seconds per run (single-threaded learners ran as 12 parallel processes; multi-threaded learners used all 16 cores).

| Model                        | ROC-AUC         | PR-AUC (AP)     |   AP lift | Brier           |   Log loss |   Accuracy@0.5 |   Precision@0.5 |   Recall@0.5 |   F1@0.5 |   Bal.Acc@0.5 |   F1@budget |   Fit s |   Predict s |   Runs |
|:-----------------------------|:----------------|:----------------|----------:|:----------------|-----------:|---------------:|----------------:|-------------:|---------:|--------------:|------------:|--------:|------------:|-------:|
| Majority baseline            | 0.5000 ± 0.0000 | 0.2172 ± 0.0286 |      1    | 0.1710 ± 0.0142 |     0.5259 |         0.7828 |           0     |        0     |    0     |         0.5   |       0.23  |     3.9 |         1.8 |     12 |
| Decision Tree                | 0.8032 ± 0.0087 | 0.6525 ± 0.0347 |      3.03 | 0.1152 ± 0.0084 |     0.3819 |         0.8517 |           0.779 |        0.439 |    0.561 |         0.702 |       0.578 |    21.8 |         4.6 |     12 |
| Random Forest                | 0.8323 ± 0.0073 | 0.6969 ± 0.0327 |      3.24 | 0.1259 ± 0.0112 |     0.4125 |         0.8444 |           0.668 |        0.569 |    0.612 |         0.744 |       0.604 |   100.3 |         2.6 |     12 |
| Logistic Regression (no PCA) | 0.7871 ± 0.0072 | 0.5608 ± 0.0401 |      2.6  | 0.1309 ± 0.0095 |     0.4222 |         0.8235 |           0.705 |        0.318 |    0.434 |         0.64  |       0.541 |    35.8 |         2.8 |     12 |
| PCA + Logistic Regression    | 0.7856 ± 0.0076 | 0.5573 ± 0.0409 |      2.58 | 0.1317 ± 0.0095 |     0.4243 |         0.8223 |           0.702 |        0.313 |    0.427 |         0.637 |       0.539 |    23   |         4.3 |     12 |
| AdaBoost                     | 0.8247 ± 0.0071 | 0.6815 ± 0.0328 |      3.17 | 0.1192 ± 0.0081 |     0.4    |         0.8534 |           0.815 |        0.417 |    0.551 |         0.695 |       0.593 |   565.5 |        35.9 |     12 |
| Gradient Boosting (sklearn)  | 0.8362 ± 0.0070 | 0.7028 ± 0.0323 |      3.27 | 0.1079 ± 0.0073 |     0.3582 |         0.8597 |           0.802 |        0.468 |    0.589 |         0.717 |       0.61  |   881.1 |         6   |     12 |
| XGBoost                      | 0.8368 ± 0.0070 | 0.7049 ± 0.0320 |      3.28 | 0.1293 ± 0.0121 |     0.4191 |         0.8353 |           0.623 |        0.618 |    0.619 |         0.755 |       0.611 |     7.9 |         0.7 |     12 |
| LightGBM                     | 0.8379 ± 0.0069 | 0.7055 ± 0.0325 |      3.28 | 0.1073 ± 0.0071 |     0.3565 |         0.8604 |           0.803 |        0.47  |    0.591 |         0.718 |       0.612 |     5.6 |         3.1 |     12 |
| CatBoost                     | 0.8373 ± 0.0067 | 0.7044 ± 0.0319 |      3.28 | 0.1076 ± 0.0072 |     0.3573 |         0.8602 |           0.815 |        0.458 |    0.584 |         0.714 |       0.611 |    57.7 |         0.4 |     12 |

## Fold-level results

| Model                        |   F1 ROC |   F1 PR |   F2 ROC |   F2 PR |   F3 ROC |   F3 PR |   F4 ROC |   F4 PR |
|:-----------------------------|---------:|--------:|---------:|--------:|---------:|--------:|---------:|--------:|
| Majority baseline            |    0.5   |   0.261 |    0.5   |   0.185 |    0.5   |   0.212 |    0.5   |   0.212 |
| Decision Tree                |    0.817 |   0.707 |    0.796 |   0.617 |    0.798 |   0.644 |    0.803 |   0.642 |
| Random Forest                |    0.843 |   0.747 |    0.824 |   0.661 |    0.83  |   0.691 |    0.832 |   0.689 |
| Logistic Regression (no PCA) |    0.796 |   0.618 |    0.778 |   0.512 |    0.783 |   0.547 |    0.791 |   0.566 |
| PCA + Logistic Regression    |    0.795 |   0.616 |    0.776 |   0.508 |    0.781 |   0.542 |    0.79  |   0.564 |
| AdaBoost                     |    0.836 |   0.733 |    0.818 |   0.647 |    0.821 |   0.675 |    0.824 |   0.672 |
| Gradient Boosting (sklearn)  |    0.846 |   0.752 |    0.828 |   0.666 |    0.835 |   0.698 |    0.836 |   0.695 |
| XGBoost                      |    0.847 |   0.754 |    0.829 |   0.669 |    0.836 |   0.701 |    0.835 |   0.696 |
| LightGBM                     |    0.848 |   0.755 |    0.83  |   0.668 |    0.837 |   0.702 |    0.837 |   0.697 |
| CatBoost                     |    0.847 |   0.753 |    0.83  |   0.669 |    0.836 |   0.7   |    0.836 |   0.696 |

## Seed-level results

| Model                        |   seed 0 PR-AUC (4-fold mean) |   seed 1 PR-AUC (4-fold mean) |   seed 2 PR-AUC (4-fold mean) |
|:-----------------------------|------------------------------:|------------------------------:|------------------------------:|
| Majority baseline            |                        0.2172 |                        0.2172 |                        0.2172 |
| Decision Tree                |                        0.6529 |                        0.6537 |                        0.6509 |
| Random Forest                |                        0.6971 |                        0.6968 |                        0.6969 |
| Logistic Regression (no PCA) |                        0.561  |                        0.5611 |                        0.5601 |
| PCA + Logistic Regression    |                        0.5576 |                        0.5575 |                        0.5569 |
| AdaBoost                     |                        0.6817 |                        0.6817 |                        0.6811 |
| Gradient Boosting (sklearn)  |                        0.7032 |                        0.7026 |                        0.7027 |
| XGBoost                      |                        0.7051 |                        0.705  |                        0.7047 |
| LightGBM                     |                        0.7055 |                        0.7055 |                        0.7055 |
| CatBoost                     |                        0.7047 |                        0.7044 |                        0.7041 |

The full per-run table (model × fold × seed, all metrics) is in `outputs/tables/benchmark_runs.csv`. Every run is
also logged with its parameters and timestamp in `outputs/experiments/runs.jsonl`.

![Figure 13. ROC and precision-recall curves of all models on the pooled validation predictions (Aug-Nov, seed 0; AUC / AP in the legend).](../outputs/figures/p01_roc_pr_curves.png)

![Figure 14. Reliability diagram and expected calibration error (ECE) on pooled validation predictions.](../outputs/figures/p02_calibration.png)

# Model Comparison

| Rank | Model | PR-AUC | ROC-AUC | Brier | Fit s |
|---|---|---|---|---|---|
| 1 | LightGBM | 0.7055 | 0.8379 | 0.1073 | 6 |
| 2 | XGBoost | 0.7049 | 0.8368 | 0.1293 | 8 |
| 3 | CatBoost | 0.7044 | 0.8373 | 0.1076 | 58 |
| 4 | Gradient Boosting (sklearn) | 0.7028 | 0.8362 | 0.1079 | 881 |
| 5 | Random Forest | 0.6969 | 0.8323 | 0.1259 | 100 |
| 6 | AdaBoost | 0.6815 | 0.8247 | 0.1192 | 566 |
| 7 | Decision Tree | 0.6525 | 0.8032 | 0.1152 | 22 |
| 8 | Logistic Regression (no PCA) | 0.5608 | 0.7871 | 0.1309 | 36 |
| 9 | PCA + Logistic Regression | 0.5573 | 0.7856 | 0.1317 | 23 |

**Selection.** The final model is **LightGBM**, the model with the highest mean validation PR-AUC. It
also has the highest ROC-AUC and the lowest Brier score. A paired comparison over the 12 fold-seed runs confirms it
(each pair shares the same validation month and training sample, so the large shared month effect cancels):

| LightGBM vs.                 |   mean ΔPR-AUC |   sd of Δ | PR-AUC wins   |   mean ΔROC-AUC | ROC-AUC wins   |
|:-----------------------------|---------------:|----------:|:--------------|----------------:|:---------------|
| XGBoost                      |         0.0006 |    0.0009 | 9/12          |          0.0011 | 12/12          |
| CatBoost                     |         0.0012 |    0.0009 | 10/12         |          0.0006 | 11/12          |
| Gradient Boosting (sklearn)  |         0.0027 |    0.001  | 12/12         |          0.0017 | 12/12          |
| Random Forest                |         0.0086 |    0.0015 | 12/12         |          0.0056 | 12/12          |
| AdaBoost                     |         0.024  |    0.0025 | 12/12         |          0.0132 | 12/12          |
| Decision Tree                |         0.053  |    0.0044 | 12/12         |          0.0347 | 12/12          |
| Logistic Regression (no PCA) |         0.1448 |    0.0117 | 12/12         |          0.0508 | 12/12          |
| PCA + Logistic Regression    |         0.1482 |    0.0127 | 12/12         |          0.0523 | 12/12          |

*Transparency note on a rule revision.* Before the benchmark we wrote a selection rule (v1) with a tie-break: among
models within one *unpaired* standard deviation of the best, choose the lowest standard deviation. Applied to the
results, v1 selected sklearn Gradient Boosting, because its sd was 0.0005 lower. That sd is almost entirely the
month-to-month variation that all models share (Figure 15), so the tie-break rewarded noise. It overrode a model that
is better in 12 of 12 paired runs. We therefore revised the rule (v2: highest mean PR-AUC, confirmed by paired
comparison) **using validation results only**, before the test period had ever been loaded. The superseded selection
is kept in `outputs/experiments/selected_model_v1_superseded.json`. The final choice was written to
`selected_model.json` at 2026-11-27T02:22:43+00:00 UTC (sha256 `03ee632d4fcf604f…`). The test results of *every*
model are reported in Section 20, so a reader can see that the revision does not affect any conclusion.

**Reading the ranking.**

* The four gradient-boosting implementations (LightGBM, XGBoost, CatBoost, sklearn GB) form a top tier within
  0.003 PR-AUC of each other. That is tiny compared with the month-to-month spread (≈ 0.03), but the paired
  comparison shows the order is consistent, not random. The random forest is a clear step below (−0.009 PR-AUC,
  12/12 paired losses), followed by AdaBoost and the single tuned tree. All tree models beat the two linear models by
  a wide margin.
* sklearn's exact-split `GradientBoostingClassifier` reaches almost the same accuracy as the histogram libraries but
  needs ≈ 1,000 s per fit at 100k rows against 6–8 s for LightGBM and XGBoost. At this data scale the histogram
  implementations are the only practical choice for refitting on the full 2 million rows.
* **Accuracy is misleading.** The majority baseline has ≈ 76% accuracy and zero recall. Under imbalance, PR-AUC, recall
  and balanced accuracy separate the models; accuracy does not.
* **Calibration** differs. The two tuned configurations that up-weight the positive class (Random Forest with
  `class_weight='balanced_subsample'`, XGBoost with `scale_pos_weight=3`) have inflated probabilities (expected
  calibration error 0.122 and 0.134) and the worst Brier scores among the ensembles,
  even though their ranking metrics are excellent (Figure 14). AdaBoost's scores are compressed toward 0.5, a known
  property of exponential-loss boosting (ECE 0.079). LightGBM, sklearn GB, CatBoost and the single tree
  are well calibrated out of the box (ECE ≤ 0.007). Threshold-free ranking metrics are therefore the right
  basis for the comparison. Probabilities, if used directly, should be recalibrated.

## Stability across folds and seeds

![Figure 15. PR-AUC by model and validation month (mean of 3 seeds).](../outputs/figures/p08_stability_folds.png)

| Model                        |   PR-AUC |   sd (12 runs) |   sd between folds |   sd between seeds |   worst fold |   mean rank |   best rank |   worst rank |
|:-----------------------------|---------:|---------------:|-------------------:|-------------------:|-------------:|------------:|------------:|-------------:|
| LightGBM                     |   0.7055 |         0.0325 |             0.0359 |             0.0005 |       0.6685 |      1.4167 |           1 |            3 |
| XGBoost                      |   0.7049 |         0.032  |             0.0354 |             0.0006 |       0.669  |      1.9167 |           1 |            4 |
| CatBoost                     |   0.7044 |         0.0319 |             0.0353 |             0.0004 |       0.6687 |      2.75   |           2 |            3 |
| Gradient Boosting (sklearn)  |   0.7028 |         0.0323 |             0.0357 |             0.0009 |       0.6662 |      3.9167 |           3 |            4 |
| Random Forest                |   0.6969 |         0.0327 |             0.0362 |             0.0005 |       0.6606 |      5      |           5 |            5 |
| AdaBoost                     |   0.6815 |         0.0328 |             0.0363 |             0.0008 |       0.6469 |      6      |           6 |            6 |
| Decision Tree                |   0.6525 |         0.0347 |             0.0383 |             0.0024 |       0.6169 |      7      |           7 |            7 |
| Logistic Regression (no PCA) |   0.5608 |         0.0401 |             0.0443 |             0.0008 |       0.5118 |      8      |           8 |            8 |
| PCA + Logistic Regression    |   0.5573 |         0.0409 |             0.0453 |             0.0007 |       0.5076 |      9      |           9 |            9 |

The variance decomposition is clear. The **between-fold** standard deviation (month-to-month) is an order of magnitude
larger than the **between-seed** standard deviation for every model. September, the most punctual month (LATE rate
18.5%), has the lowest PR-AUC, because AP scales with prevalence. Rankings are nonetheless stable: the same models
occupy the top ranks in every fold-seed run. Model choice matters much less than the operational regime of the
month.

# Extra Analysis and Visualizations

All analyses in this section use development data only (evaluation folds F1–F4 or their training windows). The workhorse
is LightGBM with its tuned configuration under the exact benchmark protocol (4 folds × 3 seeds, same training budget),
unless stated otherwise. For each analysis we state the research question, method, result and limitations.

## A. Information horizon: how predictable is a delay, and when?

*Question.* How does predictive power change as the checkpoint approaches departure, and which information drives
the change? *Method.* We rebuilt all features at T = 24 h, 6 h, 2 h, 1 h and 30 min before departure and trained
three feature sets at each: all features; all minus aircraft rotation; and all minus aircraft rotation and real-time
activity (what can be known without watching today's operation).

![Figure 16. ROC-AUC and PR-AUC against the checkpoint (mean ± sd over 4 folds × 3 seeds) for three feature sets.](../outputs/figures/x01_information_horizon.png)

| checkpoint   |   all features |   without aircraft rotation |   without real-time + aircraft |
|:-------------|---------------:|----------------------------:|-------------------------------:|
| T-24h        |         0.5257 |                      0.3915 |                         0.3786 |
| T-6h         |         0.5624 |                      0.4249 |                         0.4035 |
| T-2h         |         0.7055 |                      0.4698 |                         0.4278 |
| T-1h         |         0.7359 |                      0.4904 |                         0.4377 |
| T-30m        |         0.7775 |                      0.4975 |                         0.4419 |

*Result.* With all features, PR-AUC rises from **0.526** at T−24 h and
0.562 at T−6 h to **0.706** at T−2 h,
0.736 at T−1 h and **0.777** at T−30 min. The largest single step
is between T−6 h and T−2 h (+0.143): that is when most inbound
aircraft are flying, or have flown, their previous leg, so its delay becomes observable. Without real-time and
rotation information the curve is almost flat (0.379 →
0.442). Schedules and history do not change as departure approaches, and the
small rise comes from the weather report and the day boundary of the historical rates. Real-time activity alone adds a
gap that widens toward departure (+0.056
at T−30 min). The rotation group adds by far the most: +0.236
at T−2 h and +0.280 at T−30 min.

Even at T−24 h, the rotation group adds +0.134.
At that horizon almost no inbound leg has flown, so this value comes from the *scheduled* rotation structure:
turnaround length, number of earlier legs and position in the day. *Limitation.* That signal is only legitimate if the
day-ahead tail assignment equals the recorded one (Section 10). The future-invariance test holds tail assignments fixed,
so it cannot detect this kind of leakage. The rotation-free curve is therefore the conservative reading of what is
predictable a day ahead.

## B. Feature-group ablation: which information carries the signal?

*Method.* At T−2 h, the same protocol with (i) each group alone, (ii) groups added cumulatively, (iii) each group left
out.

![Figure 17. Feature-group ablation at T-2h: each group alone, cumulative addition, and leave-one-group-out (PR-AUC, mean ± sd; dashed line = prevalence).](../outputs/figures/x02_feature_group_ablation.png)

| variant              |   roc_auc_mean |   roc_auc_std |   pr_auc_mean |   pr_auc_std |   delta_pr_vs_full |
|:---------------------|---------------:|--------------:|--------------:|-------------:|-------------------:|
| only schedule        |         0.6551 |        0.0053 |        0.3245 |       0.0381 |            -0.381  |
| only static          |         0.5869 |        0.0081 |        0.2742 |       0.0383 |            -0.4313 |
| only history         |         0.6859 |        0.0149 |        0.3676 |       0.0541 |            -0.3379 |
| only weather         |         0.6217 |        0.0195 |        0.33   |       0.0525 |            -0.3755 |
| only realtime        |         0.7064 |        0.0133 |        0.442  |       0.0496 |            -0.2635 |
| only aircraft        |         0.7934 |        0.0053 |        0.6568 |       0.0308 |            -0.0487 |
| cumulative +schedule |         0.6551 |        0.0053 |        0.3245 |       0.0381 |            -0.381  |
| cumulative +static   |         0.6697 |        0.0059 |        0.3463 |       0.0374 |            -0.3592 |
| cumulative +history  |         0.6953 |        0.0121 |        0.3888 |       0.0496 |            -0.3167 |
| cumulative +weather  |         0.7125 |        0.01   |        0.4274 |       0.0495 |            -0.2781 |
| cumulative +realtime |         0.7308 |        0.0109 |        0.4702 |       0.0482 |            -0.2354 |
| cumulative +aircraft |         0.8378 |        0.007  |        0.7055 |       0.0324 |             0      |
| all minus schedule   |         0.8366 |        0.0072 |        0.7036 |       0.0328 |            -0.0019 |
| all minus static     |         0.838  |        0.0069 |        0.7054 |       0.0325 |            -0.0001 |
| all minus history    |         0.8364 |        0.0073 |        0.7043 |       0.0326 |            -0.0012 |
| all minus weather    |         0.835  |        0.0075 |        0.7022 |       0.0328 |            -0.0033 |
| all minus realtime   |         0.8331 |        0.0071 |        0.6978 |       0.0331 |            -0.0077 |
| all minus aircraft   |         0.7306 |        0.0111 |        0.4698 |       0.0482 |            -0.2357 |

*Result.* One group dominates. The **aircraft rotation** group alone reaches PR-AUC 0.657, which is
93% of the full model's 0.706. Removing it costs
**-0.236** PR-AUC, while removing any other single group costs at most
0.008.
The next strongest group alone is **real-time airport/network** activity (0.442), followed by
historical rates (0.368), weather (0.330), schedule (0.325) and
static identity (0.274; random = 0.217). The cumulative build-up shows the same picture.
Schedule → static → history → weather → real-time climbs steadily from 0.325 to
0.470, and then adding the aircraft rotation jumps to 0.706.

Two conclusions follow. (i) **Delay at T−2 h is mostly predicted by delay propagation along the aircraft's
rotation**: whether the inbound aircraft is already late, and whether its turnaround buffer can absorb it. This agrees
with BTS's own cause attribution (late aircraft is the largest cause, Figure 6). (ii) The other groups are largely
**redundant with each other**. Today's airport delays already encode the weather and the time of day, and historical
rates encode identity. So each matters little *given the others*, even though each carries signal on its own.
*Limitations.* Ablation measures marginal contribution given the other groups, not causal effect. Because the
rotation group is so dominant, the recorded-tail caveat (Section 10) matters: the model without rotation features
(PR-AUC 0.470) is a strict lower bound that does not depend on the tail assignment at all.

## C. Explainability (SHAP) and cross-model agreement

*Method.* TreeSHAP for LightGBM trained on fold F4's training window, explaining 20,000 random flights from F4's
validation month (November 2025; no test data). Group-level native importances from four other models are compared on
the same rows.

![Figure 18. SHAP summary (top 20 features) for LightGBM on November 2025 validation flights.](../outputs/figures/m03_shap_summary.png)

![Figure 19. Total mean |SHAP| per information group.](../outputs/figures/m04_shap_groups.png)

| feature                             |   mean |SHAP| |
|:------------------------------------|--------------:|
| inbound_slack_est                   |        0.5586 |
| prev_dep_delay_obs                  |        0.1855 |
| dest                                |        0.1492 |
| prev_dep_delay_est                  |        0.1366 |
| carrier_origin_late_known_frac_120m |        0.1049 |
| carrier_late_frac_obs_60m           |        0.1049 |
| hist_flightnum_late_rate_28d        |        0.0993 |
| origin_mean_arr_delay_obs_60m       |        0.0921 |
| sched_turn_min                      |        0.0865 |
| carrier                             |        0.0815 |
| origin_late_known_frac_120m         |        0.0763 |
| origin_late_known_n_120m            |        0.0638 |
| prev_dep_observed                   |        0.0626 |
| hist_carrier_origin_late_rate_7d    |        0.0572 |
| prev_leg_gap_h                      |        0.0518 |

![Figure 20. SHAP dependence for four mechanisms: projected inbound slack, inbound delay (observed or lower bound), already-late share at the origin, and scheduled hour.](../outputs/figures/m05_shap_dependence.png)

The dependence plots show interpretable mechanisms. Projected slack near or below zero (the inbound aircraft cannot
arrive in time) raises the log-odds by up to +3.7, by far the largest single effect. Inbound delay has a
threshold-then-saturation shape matching Figure 7. The already-late share at the origin acts as a step function: little
effect below ≈ 25%, then a jump. The most instructive panel is the scheduled hour. *Conditional on the real-time and
rotation features* its effect is tiny (|SHAP| < 0.15) and even turns slightly negative late in the evening. The steep
raw gradient of Figure 2 (7% → 35% LATE across the day) is therefore almost entirely the day's *accumulated delay*,
which the model observes directly, not an effect of the clock itself.

![Figure 21. Individual explanations: a confidently predicted delay (left) and a missed delay (right).](../outputs/figures/m06_shap_individual.png)

The confident true positive (left) is driven by an inbound aircraft that had left its previous gate 86 minutes late,
which leaves a projected slack of −24 minutes, on top of a congested origin. The missed delay (right) is a regional
flight to a small airport (Fort Dodge, Iowa) that left 50 minutes late. Its inbound aircraft had left 4 minutes *early*,
the projected slack was 88 minutes, and the origin and carrier showed no lateness at T. The rarely served destination
pushed the risk down further. Nothing observable at T pointed to the delay. Such cases are the *unpredictable-at-T*
delays (Section 19).

![Figure 22. Share of importance by information group across models (normalised).](../outputs/figures/m07_importance_comparison.png)

| group    |   LightGBM (SHAP) |   Random Forest (native) |   XGBoost (native) |   CatBoost (native) |   Decision Tree (native) |
|:---------|------------------:|-------------------------:|-------------------:|--------------------:|-------------------------:|
| aircraft |             0.394 |                    0.551 |              0.571 |               0.47  |                    0.822 |
| realtime |             0.193 |                    0.191 |              0.166 |               0.148 |                    0.125 |
| history  |             0.157 |                    0.138 |              0.077 |               0.134 |                    0.036 |
| weather  |             0.091 |                    0.046 |              0.038 |               0.117 |                    0.008 |
| static   |             0.087 |                    0.006 |              0.111 |               0.039 |                    0.001 |
| schedule |             0.079 |                    0.067 |              0.037 |               0.092 |                    0.008 |

All five models rank the **aircraft-rotation** group first (39%–82% of importance) and
real-time activity second. This agrees with the ablation. The models differ in how much weight they put on the static
and historical groups. Native importances of one-hot models scatter weight across many dummy columns, and
impurity importance is biased toward high-cardinality inputs, so SHAP is the more reliable reference.

## D. Airport congestion

*Question.* Is the LATE probability related to congestion observed at T? *Method.* Binned observed LATE rate and the
selected model's mean prediction, pooled validation predictions.

![Figure 23. Observed LATE rate (blue) and mean predicted probability (green) by origin backlog at T (left), scheduled departure bank size (middle) and origin weather state (right).](../outputs/figures/p07_congestion_weather.png)

| origin_late_known_frac_120m   |    obs |   pred |      n |
|:------------------------------|-------:|-------:|-------:|
| <=5%                          | 0.1078 | 0.1044 |  94714 |
| 5-10%                         | 0.1432 | 0.14   | 116194 |
| 10-20%                        | 0.1914 | 0.1899 | 248162 |
| 20-30%                        | 0.2658 | 0.2647 | 145133 |
| 30-50%                        | 0.374  | 0.3715 |  90874 |
| >50%                          | 0.6174 | 0.6158 |  30632 |

The **already-late share** at the origin (flights scheduled in the past two hours that are known to be late at T) is a
very strong congestion signal, with LATE rates rising from 10.8% to
61.7% across its bins. *Scheduled* volume, by contrast, shows essentially no association:
the LATE rate stays between 20.9% and 22.9% across
quintiles of scheduled departures in the ±30-minute bank. Hubs are scheduled to handle their own banks, so *planned*
volume is not congestion. *Realised* congestion (a growing backlog) is what predicts delay. The model's mean
predictions track the observed rates in every bin (good conditional calibration).

## E. Weather impact

| state        |    obs |   pred |      n |
|:-------------|-------:|-------:|-------:|
| VFR          | 0.2061 | 0.2035 | 671437 |
| MVFR         | 0.2182 | 0.2249 |  55516 |
| IFR          | 0.2073 | 0.2212 |  24914 |
| LIFR         | 0.2449 | 0.2271 |   7655 |
| Snow (3h)    | 0.546  | 0.5006 |   3601 |
| Thunder (3h) | 0.5627 | 0.5508 |  19127 |

*Result.* Flight category on its own barely matters. The LATE rate is 20.6% in VFR and
24.5% in LIFR (low ceilings / visibility), because airports at these hubs routinely
operate instrument approaches. **Convective and winter weather are different.** With a thunderstorm reported at the
origin in the previous 3 hours the LATE rate is 56.3%, and with snow it is
54.6%, more than twice the base rate. The model tracks the thunderstorm effect but
under-predicts snow situations slightly (rare in the training window). Still, weather adds little *once real-time
activity is known* (ablation), because the delays that weather causes become visible in airport activity before T.
Weather *forecasts* (TAFs, convective outlooks) would be legitimately available at T and would matter most at
early checkpoints. We use observations only. *Limitation:* these are associations, not causal effects; storm days
also bring traffic-management initiatives elsewhere in the network.

## F. Delay propagation and turnaround absorption

*Question.* How much scheduled turnaround buffer neutralises a late inbound aircraft? *Method.* For validation flights
whose inbound aircraft had departed by T, cross the observed inbound delay with the scheduled turnaround. We define a
new summary, the **absorption ratio**: P(LATE | buffer beyond a 30-minute minimum turn covers the inbound delay) ÷
P(LATE | it does not), for inbound delays ≥ 15 min.

![Figure 24. Observed P(LATE) by inbound departure delay (observed by T) and scheduled turnaround.](../outputs/figures/p09_propagation_absorption.png)

*Result.* For inbound delays ≥ 15 min (n = 89,966), P(LATE) is 25.6% when the buffer covers
the delay and 83.2% when it does not, an absorption ratio of **0.31**.
Long scheduled turnarounds absorb inbound delay; short turns pass it on almost one-for-one. This explains why the
model's single most important feature is the *projected slack* rather than the inbound delay itself.

## G. Class imbalance

*Question.* Does re-weighting or resampling the minority class help? *Method.* Same protocol: no weighting;
`is_unbalance` (inverse-frequency weights); `scale_pos_weight` = 2; random undersampling of the majority class to 1:1
**inside the training fold**, with probabilities corrected back to the original prior.

| variant                                    |   roc_auc_mean |   pr_auc_mean |   brier_mean |   precision_mean |   recall_mean |   f1_mean |
|:-------------------------------------------|---------------:|--------------:|-------------:|-----------------:|--------------:|----------:|
| no weighting                               |         0.8379 |        0.7055 |       0.1073 |           0.8034 |        0.4701 |    0.5912 |
| is_unbalance (inverse-frequency weights)   |         0.8373 |        0.7042 |       0.1315 |           0.5967 |        0.6411 |    0.6161 |
| scale_pos_weight = 2                       |         0.8375 |        0.7048 |       0.1159 |           0.6848 |        0.5702 |    0.62   |
| undersample majority 1:1 (prior-corrected) |         0.836  |        0.7001 |       0.1083 |           0.7929 |        0.4709 |    0.5892 |

*Result.* Ranking quality (ROC-AUC, PR-AUC) is essentially unchanged by weighting. Weighting moves probability mass
upward, which raises recall at 0.5 at the cost of precision and markedly worsens the Brier score. Undersampling with
prior correction recovers calibration but loses some information from discarded rows. With a 24% positive rate,
imbalance is a *threshold-choice* problem, not a learning problem: train unweighted and pick the operating point
explicitly (analysis H).

## H. Operational threshold analysis

![Figure 25. Precision, recall, F1 and share flagged against the threshold (left); cost-optimal threshold as a function of the cost ratio of a missed delay to a false alarm (right). Validation predictions only.](../outputs/figures/p03_thresholds.png)

The F1-maximising threshold on pooled validation predictions is **0.31**. This
operating point was fixed *before* the test run (`threshold_selection.json`). A temporal-transfer check chooses the
threshold on F1–F3 and applies it to F4. It gives F1 = 0.622,
against an oracle 0.622 on F4, so the threshold transfers well.
In a cost view, if missing a delay costs r times a false alarm, the optimal threshold falls from
0.51 (r = 1) to 0.09
(r = 10). An airline that cares mainly about catching delays should flag far more flights than the F1 point suggests.

![Figure 26. Confusion matrices of the selected model at thresholds 0.5 and the validation-chosen F1 threshold.](../outputs/figures/p04_confusion_matrices.png)

## I. Novel metrics: delay-minute capture and severity-AUC

AP treats a 16-minute and a 4-hour delay the same, but operationally they are very different. We propose two
complementary metrics:

* **Delay-minute capture @k**: the share of all positive delay minutes in the evaluation set that falls on the top-k%
  highest-risk flights. A random ranker captures k%, and an oracle that sorts by true delay is the upper bound.
* **Severity-AUC**: the ROC-AUC of the *same* scores for detecting delays of at least 30/60/120/180 minutes.

![Figure 27. Delay-minute capture curves (left) and severity-AUC (right) on pooled validation predictions.](../outputs/figures/p05_novel_delay_capture_severity.png)

| model                        |   at_10pct |   at_24pct |    auc |
|:-----------------------------|-----------:|-----------:|-------:|
| Decision Tree                |     0.4559 |     0.6689 | 0.77   |
| Random Forest                |     0.4703 |     0.6899 | 0.7888 |
| Logistic Regression (no PCA) |     0.4199 |     0.6388 | 0.7597 |
| PCA + Logistic Regression    |     0.4145 |     0.6352 | 0.757  |
| AdaBoost                     |     0.4657 |     0.6803 | 0.7836 |
| Gradient Boosting (sklearn)  |     0.4793 |     0.7025 | 0.7945 |
| XGBoost                      |     0.4804 |     0.7041 | 0.7942 |
| LightGBM                     |     0.4782 |     0.7055 | 0.7951 |
| CatBoost                     |     0.4842 |     0.7028 | 0.796  |

| model                        |   AUC ≥15 min |   AUC ≥30 min |   AUC ≥60 min |   AUC ≥120 min |   AUC ≥180 min |
|:-----------------------------|--------------:|--------------:|--------------:|---------------:|---------------:|
| Decision Tree                |        0.8074 |        0.8282 |        0.8382 |         0.8314 |         0.8195 |
| Random Forest                |        0.8339 |        0.8506 |        0.8566 |         0.8489 |         0.8367 |
| Logistic Regression (no PCA) |        0.7893 |        0.8063 |        0.822  |         0.8283 |         0.8211 |
| PCA + Logistic Regression    |        0.787  |        0.8033 |        0.8183 |         0.8243 |         0.8169 |
| AdaBoost                     |        0.8267 |        0.8425 |        0.849  |         0.8437 |         0.8324 |
| Gradient Boosting (sklearn)  |        0.8378 |        0.8553 |        0.8632 |         0.8589 |         0.8484 |
| XGBoost                      |        0.8387 |        0.8558 |        0.8627 |         0.8574 |         0.8469 |
| LightGBM                     |        0.8396 |        0.8568 |        0.8638 |         0.8583 |         0.8476 |
| CatBoost                     |        0.8389 |        0.856  |        0.8637 |         0.861  |         0.8521 |

*Result.* Flagging the riskiest 10% of flights with LightGBM captures **47.8% of all delay
minutes** (random: 10%), and flagging the top 24% (the base rate) captures **70.6%**. Severity-AUC
*rises* from 0.840 at 15 min to a peak of 0.864 at 60 min, and then eases slightly
(0.848 at 180 min) while staying above the 15-minute level. Although the models were trained only on the
15-minute label, they separate hour-long delays *better* than marginal ones. Such delays usually come from disruptions
already visible at T (a very late inbound aircraft, an airport backlog), while 15–30-minute delays are closer to noise.
The slight decline for multi-hour delays is consistent with their more idiosyncratic causes (maintenance, crew
time-outs) and with aircraft swaps. The single-tree and linear models show the steepest severity gains, which
indicates that even coarse models capture the "big disruption" signal and lose ground mainly on mild delays.

## J. Learning curve: what does the training budget cost?

![Figure 28. Validation PR-AUC of LightGBM against the number of training rows (folds F3, F4).](../outputs/figures/x03_learning_curve.png)

| training rows   |   PR-AUC F3 |   PR-AUC F4 |
|:----------------|------------:|------------:|
| 10,000          |      0.669  |      0.659  |
| 25,000          |      0.6856 |      0.6803 |
| 50,000          |      0.6958 |      0.6902 |
| 100,000         |      0.7017 |      0.6969 |
| 200,000         |      0.7065 |      0.7021 |
| 400,000         |      0.7093 |      0.7047 |
| 800,000         |      0.7105 |      0.7062 |
| full window     |      0.7118 |      0.7072 |

PR-AUC keeps improving with more data, but slowly (roughly logarithmically): each doubling of the training rows adds
less than the previous one. Training on the full window (1.6–1.8 million rows) instead of the 100,000-row benchmark
budget adds **+0.010 PR-AUC** and **+0.006
ROC-AUC** (mean of F3 and F4), at about 11× the fitting time. Going from 10,000 to 100,000 rows gains
+0.035. The budget affects all models equally, so
*rankings* are not biased by it, and the production model is refit on all development rows. The model is limited by the
information available at T, not by data volume.

# Error Analysis

![Figure 29. Selected model on pooled validation predictions: ROC-AUC by origin, carrier and scheduled hour, and daily ROC-AUC against the daily LATE rate.](../outputs/figures/p06_error_segments.png)

**Airports and carriers.** ROC-AUC ranges from 0.815 to 0.847 across
hub origins and from 0.792 to 0.860 across carriers.

| origin   |      n |   late_rate |   roc_auc |   pr_auc |   ap_lift |   mean_p |
|:---------|-------:|------------:|----------:|---------:|----------:|---------:|
| ATL      | 105692 |      0.181  |    0.8241 |   0.6432 |    3.5544 |   0.1849 |
| CLT      |  61585 |      0.207  |    0.8385 |   0.7029 |    3.396  |   0.2136 |
| DEN      | 107034 |      0.2158 |    0.8448 |   0.7219 |    3.3456 |   0.2152 |
| DFW      | 102550 |      0.265  |    0.8441 |   0.7489 |    2.8256 |   0.2516 |
| LAS      |  58909 |      0.233  |    0.8367 |   0.7222 |    3.1003 |   0.2278 |
| LAX      |  62843 |      0.1755 |    0.8324 |   0.6672 |    3.8017 |   0.1708 |
| MCO      |  50001 |      0.2287 |    0.8473 |   0.726  |    3.1747 |   0.2284 |
| ORD      | 116213 |      0.2406 |    0.8415 |   0.7299 |    3.0332 |   0.2364 |
| PHX      |  61045 |      0.2156 |    0.8474 |   0.7293 |    3.3831 |   0.2151 |
| SEA      |  56474 |      0.1914 |    0.815  |   0.6398 |    3.3436 |   0.1956 |

| carrier   |      n |   late_rate |   roc_auc |   pr_auc |   ap_lift |   mean_p |
|:----------|-------:|------------:|----------:|---------:|----------:|---------:|
| AA        | 155423 |      0.2735 |    0.8336 |   0.7495 |    2.7402 |   0.2638 |
| AS        |  35670 |      0.2148 |    0.7917 |   0.6381 |    2.9705 |   0.2255 |
| B6        |  11695 |      0.2474 |    0.8239 |   0.7086 |    2.8646 |   0.2488 |
| DL        | 132997 |      0.1614 |    0.8188 |   0.6253 |    3.8738 |   0.1637 |
| F9        |  32820 |      0.2431 |    0.8253 |   0.7255 |    2.9851 |   0.2365 |
| G4        |   2869 |      0.169  |    0.8017 |   0.6492 |    3.8404 |   0.1603 |
| MQ        |  45161 |      0.1639 |    0.8246 |   0.6247 |    3.8103 |   0.1639 |
| NK        |  19364 |      0.198  |    0.8267 |   0.6985 |    3.5278 |   0.1982 |
| OH        |  22567 |      0.1872 |    0.8432 |   0.6865 |    3.667  |   0.1954 |
| OO        |  93151 |      0.1775 |    0.8599 |   0.7043 |    3.9679 |   0.1861 |
| UA        | 102428 |      0.1895 |    0.8277 |   0.6729 |    3.5514 |   0.1849 |
| WN        | 115069 |      0.2898 |    0.8462 |   0.7657 |    2.6425 |   0.281  |
| YX        |  11157 |      0.1726 |    0.8357 |   0.6725 |    3.8958 |   0.18   |

**Time of day.** Discrimination is *worst* for the first departures of the day. ROC-AUC is
0.65 for 06:00 departures and rises steadily to 0.85 in the evening. At
T−2 h before a 06:00 departure the airport has barely opened, the aircraft usually has no earlier leg that day, and
real-time features are empty. The few early-morning delays (≈ 7%) come from causes invisible at T (maintenance,
crew, late fuelling). By the evening the day's disruption is fully observable.

**Unusual operating days.** The Spearman correlation between a day's LATE rate and the model's daily ROC-AUC is
**+0.78**: the model ranks flights *best on disrupted days*. On a bad day, delays come
from visible, propagating causes (backlog, late aircraft) that the real-time features capture. The weakest days are
the *quietest* ones (below), such as Thanksgiving Day 2025-11-27 (LATE rate 9%). There the few delays are isolated
events with no precursor at T. AP is also mechanically lower when prevalence is low. The model does not struggle
with high-disruption conditions; it struggles where delays are rare and idiosyncratic.

| sched_date   |   late_rate |   roc_auc |   pr_auc |   mean_p |
|:-------------|------------:|----------:|---------:|---------:|
| 2025-11-27   |       0.091 |     0.716 |    0.348 |    0.109 |
| 2025-11-12   |       0.101 |     0.75  |    0.426 |    0.125 |
| 2025-11-15   |       0.095 |     0.761 |    0.441 |    0.122 |
| 2025-11-01   |       0.178 |     0.772 |    0.572 |    0.18  |
| 2025-11-11   |       0.152 |     0.78  |    0.532 |    0.187 |

**False negatives vs. true positives** (validation, at the chosen threshold; medians):

| outcome   |   prev_dep_delay_est |   inbound_slack_est |   origin_late_known_frac_120m |   dep_hour |   network_late_frac_obs_60m |   wx_origin_flight_cat |   dep_delay |   share |
|:----------|---------------------:|--------------------:|------------------------------:|-----------:|----------------------------:|-----------------------:|------------:|--------:|
| FN        |                   -3 |                  68 |                         0.159 |     14.167 |                       0.153 |                      0 |          31 |   0.086 |
| FP        |                    6 |                  45 |                         0.258 |     17.1   |                       0.225 |                      0 |           1 |   0.07  |
| TN        |                   -4 |                  70 |                         0.133 |     12.633 |                       0.123 |                      0 |          -4 |   0.713 |
| TP        |                   17 |                  22 |                         0.264 |     17.083 |                       0.231 |                      0 |          50 |   0.131 |

There are 67,656 missed delays. In 77.7% of them the inbound aircraft was on
time (delay estimate ≤ 5 min) at T. Their median actual delay is 31 min, against
50 min for correctly flagged delays. The typical miss is a *short* delay with no precursor
at T: a late boarding, a minor mechanical, a slot assigned after T. **False positives** have high inbound delay or
backlog at T but still departed on time, typically because of turnaround buffers, aircraft swaps or quick recovery.

# Final Test Evaluation

**Test period:** 2026-01-02 to 2026-09-30, the year after the development year. First test day
**2026-01-02**; gap day 2026-01-01. **1,748,813 flights**, LATE rate
25.7%. Every model was trained on 2025 data only and frozen. The 2026 data were loaded once, by
`scripts/run_final_test.py`, after the model, its hyper-parameters and the decision threshold had been fixed on 2025
validation data. Nothing was changed afterwards. *Disclosure:* the first execution of the script aborted with a Windows
out-of-resources error while sending the test frame to parallel worker processes, *before any prediction or metric
was computed* (log kept in `outputs/logs/final_test_attempt1_crashed.log`). The script was changed so that workers
receive only training data and the test set is scored in the main process. It was then run once to completion.

## All models, benchmark protocol (training rows sampled from all of 2025, 3 seeds)

| Model                        | ROC-AUC (test)   | PR-AUC (test)   |   AP lift |   Brier |   Recall@0.5 |   F1@budget |
|:-----------------------------|:-----------------|:----------------|----------:|--------:|-------------:|------------:|
| Majority baseline            | 0.5000 ± 0.0000  | 0.2565 ± 0.0000 |      1    |  0.191  |        0     |       0.249 |
| Decision Tree                | 0.8179 ± 0.0013  | 0.7002 ± 0.0032 |      2.73 |  0.1261 |        0.507 |       0.63  |
| Random Forest                | 0.8404 ± 0.0004  | 0.7386 ± 0.0007 |      2.88 |  0.1415 |        0.65  |       0.648 |
| Logistic Regression (no PCA) | 0.7948 ± 0.0003  | 0.6135 ± 0.0005 |      2.39 |  0.1433 |        0.404 |       0.578 |
| PCA + Logistic Regression    | 0.7932 ± 0.0005  | 0.6107 ± 0.0002 |      2.38 |  0.1438 |        0.402 |       0.577 |
| AdaBoost                     | 0.8325 ± 0.0001  | 0.7226 ± 0.0011 |      2.82 |  0.1299 |        0.48  |       0.638 |
| Gradient Boosting (sklearn)  | 0.8445 ± 0.0004  | 0.7434 ± 0.0005 |      2.9  |  0.1184 |        0.538 |       0.654 |
| XGBoost                      | 0.8450 ± 0.0002  | 0.7460 ± 0.0002 |      2.91 |  0.1445 |        0.691 |       0.656 |
| LightGBM                     | 0.8461 ± 0.0005  | 0.7463 ± 0.0006 |      2.91 |  0.1177 |        0.54  |       0.657 |
| CatBoost                     | 0.8454 ± 0.0001  | 0.7454 ± 0.0002 |      2.91 |  0.1177 |        0.527 |       0.656 |

(The ± here is across 3 training seeds on the same test period. It does not measure temporal variability; the
day-block bootstrap and the monthly breakdown below do.)

## Pre-registered production model

LightGBM, refit on all 2,173,909 development flights of 2025:

| Metric | Value |
|---|---|
| ROC-AUC | **0.8519** (95% day-block bootstrap CI 0.8492–0.8545, 500 replicates over 272 days) |
| PR-AUC (Average Precision) | **0.7562** (95% CI 0.7475–0.7642); prevalence 0.2565; lift 2.95 |
| Brier score / log loss | 0.1152 / 0.3755 |
| At validation-chosen threshold 0.31: precision / recall / F1 | 0.653 / 0.671 / 0.662 |
| Accuracy / balanced accuracy at that threshold | 0.824 / 0.774 |
| Confusion matrix (TN, FP, FN, TP) | 1,140,468, 159,714, 147,696, 300,935 |
| At alert budget (top 24.2% flagged): precision / recall | 0.683 / 0.645 |

## Validation (2025) vs. test (2026)

| Model                        |   ROC val |   ROC test |   PR val |   PR test |   AP lift val |   AP lift test |
|:-----------------------------|----------:|-----------:|---------:|----------:|--------------:|---------------:|
| Majority baseline            |    0.5    |     0.5    |   0.2172 |    0.2565 |        1      |         1      |
| Decision Tree                |    0.8032 |     0.8179 |   0.6525 |    0.7002 |        3.0322 |         2.7293 |
| Random Forest                |    0.8323 |     0.8404 |   0.6969 |    0.7386 |        3.2407 |         2.879  |
| Logistic Regression (no PCA) |    0.7871 |     0.7948 |   0.5608 |    0.6135 |        2.6003 |         2.3916 |
| PCA + Logistic Regression    |    0.7856 |     0.7932 |   0.5573 |    0.6107 |        2.584  |         2.3807 |
| AdaBoost                     |    0.8247 |     0.8325 |   0.6815 |    0.7226 |        3.1687 |         2.8168 |
| Gradient Boosting (sklearn)  |    0.8362 |     0.8445 |   0.7028 |    0.7434 |        3.2684 |         2.898  |
| XGBoost                      |    0.8368 |     0.845  |   0.7049 |    0.746  |        3.2784 |         2.908  |
| LightGBM                     |    0.8379 |     0.8461 |   0.7055 |    0.7463 |        3.281  |         2.9092 |
| CatBoost                     |    0.8373 |     0.8454 |   0.7044 |    0.7454 |        3.2759 |         2.9057 |

![Figure 30. PR-AUC on 2025 validation (Aug-Nov) vs. the 2026 test period for every model.](../outputs/figures/t02_val_vs_test.png)

The Spearman rank correlation between the validation and the test ranking of the ten models is **1.00**: the
ranking carries over exactly. Every model's ROC-AUC is *higher* on 2026 than on the 2025 validation months. PR-AUC rises
too, but that partly reflects the higher prevalence. Neither AP nor AP lift is prevalence-free: lift is capped at
1/prevalence (4.60 for the validation months, 3.90 for 2026), which is why the lift
*falls* even though discrimination improves. ROC-AUC is the clean cross-period comparison.

## Model ageing: performance month by month in 2026

![Figure 31. The frozen 2025 model scored in each 2026 month: ROC-AUC (left) and AP lift (middle) against the range of the 2025 validation folds (shaded), and observed vs. mean predicted LATE rate (right).](../outputs/figures/t01_test_monthly_ageing.png)

| month   |       n |   late_rate |   mean_p |   roc_auc |   pr_auc |   ap_lift |   brier |
|:--------|--------:|------------:|---------:|----------:|---------:|----------:|--------:|
| 2026-01 | 169,196 |      0.2225 |   0.2319 |    0.8341 |   0.6941 |    3.1202 |  0.1134 |
| 2026-02 | 170,963 |      0.2085 |   0.2137 |    0.8296 |   0.6857 |    3.2888 |  0.1079 |
| 2026-03 | 199,675 |      0.2616 |   0.2709 |    0.8504 |   0.7544 |    2.8843 |  0.1179 |
| 2026-04 | 199,643 |      0.2184 |   0.2296 |    0.8462 |   0.723  |    3.3103 |  0.1054 |
| 2026-05 | 205,539 |      0.2418 |   0.2456 |    0.8467 |   0.7396 |    3.059  |  0.1127 |
| 2026-06 | 200,377 |      0.2914 |   0.2938 |    0.8621 |   0.7911 |    2.7149 |  0.1202 |
| 2026-07 | 208,038 |      0.3152 |   0.3276 |    0.8595 |   0.8019 |    2.5439 |  0.1264 |
| 2026-08 | 201,965 |      0.2919 |   0.2978 |    0.858  |   0.7877 |    2.6988 |  0.1215 |
| 2026-09 | 193,417 |      0.2425 |   0.2451 |    0.8525 |   0.7528 |    3.1044 |  0.1096 |

Monthly test ROC-AUC ranges from 0.830 to 0.862, at or above the range of the 2025 validation folds (0.830–0.848). AP lift ranges
from 2.54 to 3.31 (validation 2.90–3.62). Over nine months without retraining, a linear fit of monthly ROC-AUC against months since the end of training has
slope +0.0032 per month: no decay at all. The slight upward drift follows the seasonal rise in delays into the summer (Spearman correlation of monthly LATE rate and ROC-AUC +0.92; Section 19 showed that ranking is easiest on disrupted days); it does not mean the model improves. The weakest month is 2026-02 and the strongest
2026-06.

![Figure 32. Test period 2026: weekly observed vs. mean predicted LATE rate (top) and weekly ROC-AUC (bottom).](../outputs/figures/t03_test_weekly.png)

Weekly ROC-AUC ranges from 0.814 to 0.869. The mean predicted
probability over the test period is 0.263, against an observed LATE rate of
0.257.

# Discussion and Interpretation

**What is predictable, and from what?** Two hours before departure, a flight's punctuality is predicted above all by
**delay propagation along its aircraft's rotation**: whether the inbound aircraft is already late at T, and whether
the scheduled turnaround can absorb that delay (absorption ratio ≈ 0.31). Real-time congestion at the airport and in
the network comes second. Static knowledge (schedule, route, carrier, history) yields a useful but much weaker model,
and its quality cannot improve as departure approaches. Weather observations are individually associated with delays
(thunderstorms and snow roughly double the LATE rate), but by T their effect is largely already visible in airport
activity. These groups are largely redundant with each other, while the rotation information is not.

**How much is predictable?** Even at T−30 min a substantial share of LATE flights is not identifiable. The missed
cases are dominated by short delays without precursors at T. At the 15-minute threshold part of the variance is
irreducible from the information available. Severity-AUC shows that *large* delays are considerably more predictable
than marginal ones. An operational system should therefore rank by risk and act on the top of the list, rather than
read the 15-minute label as binary truth.

**Which model?** Under a fair protocol the four gradient-boosting implementations lie within 0.003 PR-AUC of each
other. The paired comparison shows LightGBM marginally but consistently ahead, and the same order holds on 2026. The
random forest is a clear step below, then AdaBoost and the single tree; the linear models trail far behind. The month
explains far more variance than the model choice. Beyond accuracy, the practical differentiators are training cost
(≈ 6 s for LightGBM vs. ≈ 900 s for sklearn GB at the same budget), native handling of missing values and categories,
and calibration. PCA did not help the linear model, and a single tree is a clear but interpretable step down.

**Validation vs. test.** The model was trained on 2025 and scored, frozen, on nine months of 2026. Pooled test
ROC-AUC is 0.852 (validation 0.838). Monthly test ROC-AUC spans
0.830–0.862, with a trend of +0.0032 per
month. The reason it transfers is that the strongest features are *observations* of each day's state (the inbound
aircraft, the airport backlog), not memorised calendar patterns. They mean the same thing in 2026 as in 2025, even when
schedules, fleets and demand change. This is the main argument for real-time features over calendar features when the
deployment period differs from the training period.

# Limitations

1. **Recorded vs. planned aircraft (main residual leakage risk).** BTS stores the tail that actually operated a leg, so
   an aircraft swap decided after T is reflected in the rotation features. This biases performance *optimistically*
   for swapped flights. The rotation group is also the dominant signal (ablation: −0.24 PR-AUC without it), so the
   reported figures should be read as an upper estimate. The rotation-free model (validation PR-AUC ≈ 0.47, ROC-AUC
   ≈ 0.73) is a strict lower bound that is immune to this issue. A production system must use the rotation plan as
   known at T. Swap records, or a carrier's planned-rotation feed, would remove the ambiguity.
2. **Cancellation timing is unknown**, so cancelled legs are counted as scheduled and "not departed" in congestion
   features (conservative), and the cancellation status of future flights is never used.
3. **Partial traffic coverage.** BTS covers 14 reporting carriers only; regional, international, cargo and general
   aviation traffic are missing from the congestion counts.
4. **Weather is observational.** No forecasts (TAF, convective outlooks) or ATC programme data (ground delay programmes,
   ground stops) are used, although they would be legitimately available at T. Destination weather is missing for
   destinations outside the 40 largest airports.
5. **One year, ten hubs.** Seasonal effects cannot be learned across years (month excluded). Results may not transfer
   to small airports, where rotation and congestion dynamics differ.
6. **Training budget.** Benchmark models train on 100k rows per fold for parity with the slow sklearn learners. The
   learning curve shows a modest cost, equal for all models.
7. **Observational associations.** Weather, congestion and propagation results are associations, not causal effects.
8. **Fold variance.** Four validation months and nine test months are still a limited sample of operating regimes.
   The day-block bootstrap quantifies within-period uncertainty but not unseen regimes (e.g. a major IT outage).

# Conclusion

We built a leakage-audited, fully reproducible pipeline that predicts LATE departures two hours ahead at the 10
busiest U.S. airports. It is developed on 2.17 million flights of 2025 and tested on 1.75 million flights of 2026. Nine required benchmark components (plus a no-PCA logistic regression) were
evaluated under one forward-chaining protocol, with tuning folds kept separate from evaluation folds and a single,
pre-registered test run. The selected LightGBM achieves ROC-AUC 0.852 and PR-AUC
0.756 on January–September 2026 (prevalence 0.257), a year it never saw. Its predictive power comes predominantly
from same-day observations: the delay state of the inbound aircraft relative to its turnaround buffer, and the backlog at
the airport. Predictability grows steadily from PR-AUC 0.526 at T−24 h to 0.777 at T−30 min, and severe delays
are markedly more predictable than marginal ones. The most valuable next steps are rotation plans as known at T,
ATC programme data and weather forecasts.

# References

1. U.S. Department of Transportation, Bureau of Transportation Statistics. *Reporting Carrier On-Time Performance
   (1987–present)*, TranStats database. https://www.transtats.bts.gov/ — files for January 2025 – September 2026, downloaded
   2026-11-26. Public domain.
2. U.S. Code of Federal Regulations, 14 CFR Part 234 — Airline Service Quality Performance Reports.
3. Iowa Environmental Mesonet, Iowa State University. *ASOS-AWOS-METAR Data Download*.
   https://mesonet.agron.iastate.edu/request/download.phtml — downloaded 2026-11-26.
4. Federal Aviation Administration. *Aeronautical Information Manual*, ch. 7 (METAR) and flight-category definitions
   (VFR/MVFR/IFR/LIFR).
5. Borsetti, M. *airportsdata* (MIT licence). https://github.com/mborsetti/airportsdata
6. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
7. Chen, T., Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
8. Ke, G. et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *NeurIPS 30*.
9. Prokhorenkova, L. et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS 31*.
10. Breiman, L. (2001). Random Forests. *Machine Learning* 45, 5–32.
11. Freund, Y., Schapire, R. (1997). A decision-theoretic generalization of on-line learning and an application to
    boosting. *J. Computer and System Sciences* 55(1), 119–139.
12. Friedman, J. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics* 29(5).
13. Breiman, L., Friedman, J., Olshen, R., Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
14. Jolliffe, I. (2002). *Principal Component Analysis*, 2nd ed. Springer.
15. Lundberg, S., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS 30*; Lundberg et al.
    (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine
    Intelligence* 2, 56–67.
16. Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating
    binary classifiers on imbalanced datasets. *PLoS ONE* 10(3).
17. Bergmeir, C., Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation.
    *Information Sciences* 191, 192–213.
18. Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in data mining: formulation, detection, and
    avoidance. *ACM TKDD* 6(4).
19. Rebollo, J. J., Balakrishnan, H. (2014). Characterization and prediction of air traffic delays. *Transportation
    Research Part C* 44, 231–241.
20. Saerens, M., Latinne, P., Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori
    probabilities. *Neural Computation* 14(1), 21–41.

<!-- pagebreak -->

# Appendix

## A. Complete column audit of all 95 model inputs

| column                              | group    | category         | justification                                                                                                            |
|:------------------------------------|:---------|:-----------------|:-------------------------------------------------------------------------------------------------------------------------|
| has_prev_leg                        | aircraft | known-in-advance | Whether the tail has an earlier scheduled leg (rotation plan).                                                           |
| inbound_slack_est                   | aircraft | observed-by-T    | Scheduled dep minus observed/projected inbound arrival (projection uses only T-info).                                    |
| prev2_dep_delay_est                 | aircraft | observed-by-T    | Two-legs-back delay (observed by T or lower bound).                                                                      |
| prev_arr_delay_obs                  | aircraft | observed-by-T    | Inbound arrival delay, only if arrived by T.                                                                             |
| prev_arr_observed                   | aircraft | observed-by-T    | Whether the inbound leg had arrived by T.                                                                                |
| prev_chain_ok                       | aircraft | known-in-advance | Previous leg's scheduled destination equals this origin.                                                                 |
| prev_dep_delay_est                  | aircraft | observed-by-T    | Inbound leg delay if departed by T, else observable lower bound max(0, T - sched).                                       |
| prev_dep_delay_obs                  | aircraft | observed-by-T    | Inbound leg departure delay, only if departed by T (else missing).                                                       |
| prev_dep_observed                   | aircraft | observed-by-T    | Whether the inbound leg had left its gate by T.                                                                          |
| prev_leg_gap_h                      | aircraft | known-in-advance | Hours between previous leg's and this leg's scheduled departures.                                                        |
| sched_turn_min                      | aircraft | known-in-advance | Scheduled turnaround: this CRS dep - previous leg CRS arrival.                                                           |
| tail_legs_prior_18h                 | aircraft | known-in-advance | Legs this aircraft is scheduled to fly in the 18 h before.                                                               |
| hist_carrier_late_rate_7d           | history  | observed-by-T    | LATE rate of carrier (all US) over the 7 complete UTC day(s) before T's day (all departed before T).                     |
| hist_carrier_origin_late_rate_28d   | history  | observed-by-T    | LATE rate of carrier at origin over the 28 complete UTC day(s) before T's day (all departed before T).                   |
| hist_carrier_origin_late_rate_7d    | history  | observed-by-T    | LATE rate of carrier at origin over the 7 complete UTC day(s) before T's day (all departed before T).                    |
| hist_carrier_origin_n_28d           | history  | observed-by-T    | number of departures of carrier at origin over the 28 complete UTC day(s) before T's day (all departed before T).        |
| hist_carrier_origin_n_7d            | history  | observed-by-T    | number of departures of carrier at origin over the 7 complete UTC day(s) before T's day (all departed before T).         |
| hist_dest_outbound_late_rate_7d     | history  | observed-by-T    | LATE rate of departures from the destination over the 7 complete UTC day(s) before T's day (all departed before T).      |
| hist_flightnum_late_rate_28d        | history  | observed-by-T    | LATE rate of carrier + flight number over the 28 complete UTC day(s) before T's day (all departed before T).             |
| hist_flightnum_mean_delay_28d       | history  | observed-by-T    | mean delay of carrier + flight number over the 28 complete UTC day(s) before T's day (all departed before T).            |
| hist_flightnum_n_28d                | history  | observed-by-T    | number of departures of carrier + flight number over the 28 complete UTC day(s) before T's day (all departed before T).  |
| hist_origin_hour_late_rate_28d      | history  | observed-by-T    | LATE rate of origin x scheduled hour over the 28 complete UTC day(s) before T's day (all departed before T).             |
| hist_origin_late_rate_1d            | history  | observed-by-T    | LATE rate of origin airport over the 1 complete UTC day(s) before T's day (all departed before T).                       |
| hist_origin_late_rate_7d            | history  | observed-by-T    | LATE rate of origin airport over the 7 complete UTC day(s) before T's day (all departed before T).                       |
| hist_origin_mean_delay_1d           | history  | observed-by-T    | mean delay of origin airport over the 1 complete UTC day(s) before T's day (all departed before T).                      |
| hist_origin_mean_delay_7d           | history  | observed-by-T    | mean delay of origin airport over the 7 complete UTC day(s) before T's day (all departed before T).                      |
| hist_origin_n_1d                    | history  | observed-by-T    | number of departures of origin airport over the 1 complete UTC day(s) before T's day (all departed before T).            |
| hist_origin_n_7d                    | history  | observed-by-T    | number of departures of origin airport over the 7 complete UTC day(s) before T's day (all departed before T).            |
| hist_route_late_rate_28d            | history  | observed-by-T    | LATE rate of origin-destination route over the 28 complete UTC day(s) before T's day (all departed before T).            |
| hist_route_mean_delay_28d           | history  | observed-by-T    | mean delay of origin-destination route over the 28 complete UTC day(s) before T's day (all departed before T).           |
| hist_route_n_28d                    | history  | observed-by-T    | number of departures of origin-destination route over the 28 complete UTC day(s) before T's day (all departed before T). |
| hist_tail_late_rate_7d              | history  | observed-by-T    | LATE rate of this aircraft over the 7 complete UTC day(s) before T's day (all departed before T).                        |
| carrier_late_frac_obs_60m           | realtime | observed-by-T    | Carrier's network-wide late share of departures in (T-60, T].                                                            |
| carrier_origin_late_known_frac_120m | realtime | observed-by-T    | Same, restricted to this carrier at this origin.                                                                         |
| dest_deps_obs_60m                   | realtime | observed-by-T    | Departures observed at the destination airport in (T-60, T].                                                             |
| dest_late_frac_obs_60m              | realtime | observed-by-T    | Late share of destination-airport departures in (T-60, T].                                                               |
| dest_mean_delay_obs_60m             | realtime | observed-by-T    | Mean delay of destination-airport departures in (T-60, T].                                                               |
| network_late_frac_obs_60m           | realtime | observed-by-T    | National late share of departures in (T-60, T].                                                                          |
| origin_arrs_obs_60m                 | realtime | observed-by-T    | Arrivals observed at origin in (T-60, T].                                                                                |
| origin_deps_obs_60m                 | realtime | observed-by-T    | Departures actually observed at origin in (T-60, T].                                                                     |
| origin_late_frac_obs_60m            | realtime | observed-by-T    | Share of those departures that were >= 15 min late.                                                                      |
| origin_late_known_frac_120m         | realtime | observed-by-T    | Share of origin flights scheduled in (T-120, T-15] already known to be late at T.                                        |
| origin_late_known_n_120m            | realtime | observed-by-T    | Count of such already-late origin flights (backlog).                                                                     |
| origin_mean_arr_delay_obs_60m       | realtime | observed-by-T    | Mean arrival delay of those arrivals.                                                                                    |
| origin_mean_delay_obs_60m           | realtime | observed-by-T    | Mean delay of departures observed at origin in (T-60, T].                                                                |
| carrier_share_origin_1h             | schedule | known-in-advance | Carrier's share of scheduled origin departures that hour (hub banks).                                                    |
| crs_elapsed                         | schedule | known-in-advance | Scheduled block time from the timetable.                                                                                 |
| day_of_week                         | schedule | known-in-advance | Weekday of the scheduled date.                                                                                           |
| days_to_holiday                     | schedule | known-in-advance | Signed days to nearest US federal holiday (fixed calendar).                                                              |
| dep_hour                            | schedule | known-in-advance | Scheduled local departure hour.                                                                                          |
| dep_time_cos                        | schedule | known-in-advance | Cyclical encoding of scheduled clock time.                                                                               |
| dep_time_sin                        | schedule | known-in-advance | Cyclical encoding of scheduled clock time.                                                                               |
| distance                            | schedule | known-in-advance | Route distance.                                                                                                          |
| dow_cos                             | schedule | known-in-advance | Cyclical weekday encoding.                                                                                               |
| dow_sin                             | schedule | known-in-advance | Cyclical weekday encoding.                                                                                               |
| sched_arr_dest_1h                   | schedule | known-in-advance | Arrivals scheduled at destination around scheduled arrival.                                                              |
| sched_arr_origin_1h                 | schedule | known-in-advance | Arrivals scheduled at origin within +/-30 min (published timetable).                                                     |
| sched_dep_dest_1h                   | schedule | known-in-advance | Departures scheduled at destination around scheduled arrival.                                                            |
| sched_dep_origin_1h                 | schedule | known-in-advance | Departures scheduled at origin within +/-30 min (published timetable).                                                   |
| sched_speed_mph                     | schedule | known-in-advance | Distance / scheduled block time - proxy for schedule padding.                                                            |
| carrier                             | static   | static           | Operating carrier identity.                                                                                              |
| dest                                | static   | static           | Destination airport identity.                                                                                            |
| origin                              | static   | static           | Origin airport identity.                                                                                                 |
| wx_dest_ceiling_ft                  | weather  | observed-by-T    | Dest METAR ceiling height; latest report with valid <= T-10 min.                                                         |
| wx_dest_flight_cat                  | weather  | observed-by-T    | Dest METAR FAA flight category (VFR..LIFR); latest report with valid <= T-10 min.                                        |
| wx_dest_flight_cat_max_3h           | weather  | observed-by-T    | Dest METAR worst flight category, 3 h trailing; latest report with valid <= T-10 min.                                    |
| wx_dest_gust_kt                     | weather  | observed-by-T    | Dest METAR gust speed; latest report with valid <= T-10 min.                                                             |
| wx_dest_obs_age_min                 | weather  | observed-by-T    | Age of the latest usable destination METAR at T.                                                                         |
| wx_dest_snow_any_3h                 | weather  | observed-by-T    | Dest METAR any snow, 3 h trailing; latest report with valid <= T-10 min.                                                 |
| wx_dest_thunder_any_3h              | weather  | observed-by-T    | Dest METAR any thunderstorm, 3 h trailing; latest report with valid <= T-10 min.                                         |
| wx_dest_vis_mi                      | weather  | observed-by-T    | Dest METAR visibility; latest report with valid <= T-10 min.                                                             |
| wx_dest_wind_kt                     | weather  | observed-by-T    | Dest METAR wind speed; latest report with valid <= T-10 min.                                                             |
| wx_dest_wx_snow                     | weather  | observed-by-T    | Dest METAR snow/ice pellets reported; latest report with valid <= T-10 min.                                              |
| wx_dest_wx_thunder                  | weather  | observed-by-T    | Dest METAR thunderstorm reported; latest report with valid <= T-10 min.                                                  |
| wx_origin_ceiling_ft                | weather  | observed-by-T    | Origin METAR ceiling height; latest report with valid <= T-10 min.                                                       |
| wx_origin_dewpt_spread              | weather  | observed-by-T    | Origin METAR temperature-dewpoint spread (fog risk); latest report with valid <= T-10 min.                               |
| wx_origin_flight_cat                | weather  | observed-by-T    | Origin METAR FAA flight category (VFR..LIFR); latest report with valid <= T-10 min.                                      |
| wx_origin_flight_cat_max_3h         | weather  | observed-by-T    | Origin METAR worst flight category, 3 h trailing; latest report with valid <= T-10 min.                                  |
| wx_origin_gust_kt                   | weather  | observed-by-T    | Origin METAR gust speed; latest report with valid <= T-10 min.                                                           |
| wx_origin_gust_max_3h               | weather  | observed-by-T    | Origin METAR max gust, 3 h trailing; latest report with valid <= T-10 min.                                               |
| wx_origin_obs_age_min               | weather  | observed-by-T    | Age of the latest usable METAR at T (valid <= T-10 min).                                                                 |
| wx_origin_precip_in                 | weather  | observed-by-T    | Origin METAR hourly precipitation; latest report with valid <= T-10 min.                                                 |
| wx_origin_precip_max_3h             | weather  | observed-by-T    | Origin METAR max precipitation, 3 h trailing; latest report with valid <= T-10 min.                                      |
| wx_origin_snow_any_3h               | weather  | observed-by-T    | Origin METAR any snow, 3 h trailing; latest report with valid <= T-10 min.                                               |
| wx_origin_temp_f                    | weather  | observed-by-T    | Origin METAR temperature; latest report with valid <= T-10 min.                                                          |
| wx_origin_thunder_any_3h            | weather  | observed-by-T    | Origin METAR any thunderstorm, 3 h trailing; latest report with valid <= T-10 min.                                       |
| wx_origin_vis_mi                    | weather  | observed-by-T    | Origin METAR visibility; latest report with valid <= T-10 min.                                                           |
| wx_origin_vis_min_3h                | weather  | observed-by-T    | Origin METAR minimum visibility, 3 h before the report; latest report with valid <= T-10 min.                            |
| wx_origin_wind_kt                   | weather  | observed-by-T    | Origin METAR wind speed; latest report with valid <= T-10 min.                                                           |
| wx_origin_wind_max_3h               | weather  | observed-by-T    | Origin METAR max wind, 3 h trailing; latest report with valid <= T-10 min.                                               |
| wx_origin_wx_fog                    | weather  | observed-by-T    | Origin METAR fog/mist/haze; latest report with valid <= T-10 min.                                                        |
| wx_origin_wx_freezing               | weather  | observed-by-T    | Origin METAR freezing precipitation/fog; latest report with valid <= T-10 min.                                           |
| wx_origin_wx_rain                   | weather  | observed-by-T    | Origin METAR rain/drizzle; latest report with valid <= T-10 min.                                                         |
| wx_origin_wx_snow                   | weather  | observed-by-T    | Origin METAR snow/ice pellets reported; latest report with valid <= T-10 min.                                            |
| wx_origin_wx_thunder                | weather  | observed-by-T    | Origin METAR thunderstorm reported; latest report with valid <= T-10 min.                                                |

## B. Reproduction

```
python -m venv .venv && .venv\Scripts\activate      # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m scripts.run_pipeline                        # download -> build -> eda -> tests -> tuning -> benchmark -> extra -> final -> report
```

Individual stages: `python -m scripts.build_dataset`, `python -m pytest tests`, `python -m scripts.run_tuning`,
`python -m scripts.run_benchmarks`, `python -m scripts.run_extra_analysis`, `python -m scripts.run_final_test`,
`python -m scripts.generate_report`, `python -m scripts.make_notebooks`. Configuration: `config/config.yaml`.
Software: Python 3.13.5, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0,
catboost 1.2.10, shap 0.54.1 (full pins in `requirements.txt`).

## C. Search spaces

| Model                        | Search space                                                                                                                                                                                                                                                                                                |
|:-----------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Decision Tree                | max_depth: [4, 6, 8, 10, 12, 16, 20, None]; min_samples_leaf: [20, 50, 100, 200, 500, 1000]; min_samples_split: [2, 50, 200]; criterion: ['gini', 'entropy']; ccp_alpha: [0.0, 1e-05, 3e-05, 0.0001, 0.0003]; class_weight: [None, 'balanced']                                                              |
| Random Forest                | n_estimators: [200, 300, 500]; max_depth: [10, 14, 18, 24, None]; max_features: ['sqrt', 0.2, 0.35, 0.5]; min_samples_leaf: [1, 5, 20, 50, 100]; class_weight: [None, 'balanced_subsample']; max_samples: [None, 0.5]                                                                                       |
| Logistic Regression (no PCA) | C: [0.001, 0.01, 0.1, 1.0, 10.0]; class_weight: [None, 'balanced']                                                                                                                                                                                                                                          |
| PCA + Logistic Regression    | n_components: [5, 10, 20, 30, 45, 60, 0.8, 0.9, 0.95, 0.99]; C: [0.01, 0.1, 1.0]; class_weight: [None]                                                                                                                                                                                                      |
| AdaBoost                     | base_depth: [1, 2, 3]; n_estimators: [100, 200, 400]; learning_rate: [0.1, 0.3, 0.5, 1.0]; base_min_leaf: [1, 50, 200]                                                                                                                                                                                      |
| Gradient Boosting (sklearn)  | n_estimators: [150, 250, 400]; learning_rate: [0.05, 0.1, 0.2]; max_depth: [3, 4, 5, 6]; subsample: [0.6, 0.8, 1.0]; min_samples_leaf: [20, 50, 200]; max_features: [None, 0.5]                                                                                                                             |
| XGBoost                      | n_estimators: [300, 500, 800]; learning_rate: [0.02, 0.05, 0.1]; max_depth: [4, 6, 8]; subsample: [0.7, 0.85, 1.0]; colsample_bytree: [0.5, 0.7, 0.9]; min_child_weight: [1, 5, 20]; reg_lambda: [0.5, 1.0, 5.0]; reg_alpha: [0.0, 0.5, 2.0]; scale_pos_weight: [1.0, 3.0]                                  |
| LightGBM                     | n_estimators: [300, 500, 800]; learning_rate: [0.02, 0.05, 0.1]; num_leaves: [31, 63, 127, 255]; min_child_samples: [20, 50, 200, 500]; subsample: [0.7, 0.85, 1.0]; subsample_freq: [1]; colsample_bytree: [0.5, 0.7, 0.9]; reg_lambda: [0.0, 1.0, 5.0]; is_unbalance: [False, True]; cat_smooth: [10, 50] |
| CatBoost                     | iterations: [400, 700, 1000]; learning_rate: [0.03, 0.06, 0.1]; depth: [4, 6, 8]; l2_leaf_reg: [1.0, 3.0, 10.0]; auto_class_weights: [None, 'Balanced']; border_count: [128, 254]                                                                                                                           |