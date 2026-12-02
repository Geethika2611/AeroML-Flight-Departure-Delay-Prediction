# Will This Flight Leave Late? — Flight Departure Delay Prediction

Repository: https://github.com/Geethika2611/AeroML-Flight-Departure-Delay-Prediction

**Live app: https://aeroml-delay-predictor.streamlit.app/** Try the final model in your browser: predict a flight,
check a real 2026 flight against what actually happened, and see why the model decided as it did. No installation
needed. See [User interface](#user-interface).

A leakage-audited, reproducible machine-learning study that predicts, **2 hours before scheduled departure**, whether a
U.S. domestic flight will leave the gate **at least 15 minutes late**. It also measures *how much* of a delay is
predictable from *which kind* of information, and how predictability changes as departure approaches.

* **Data:** BTS on-time records for all of 2025 (7.0 M scheduled legs, 14 carriers, 350 airports) and January–September
  2026 (5.3 M legs), plus METAR weather for the 40 busiest airports.
* **Train on one year, test on the next:** models are developed on 2025 (2.17 M departures from the 10 busiest U.S.
  airports: ORD, DEN, DFW, ATL, CLT, PHX, LAX, LAS, SEA, MCO) and evaluated once, frozen, on 1.75 M departures of 2026.
* **Features:** 95 audited features in six groups, all computed strictly from information available at the
  checkpoint T and verified by an automated *future-invariance* leakage test.
* **Models:** majority baseline, Decision Tree, Random Forest, Logistic Regression ± PCA, AdaBoost, sklearn Gradient
  Boosting, XGBoost, LightGBM and CatBoost, all under one forward-chaining protocol (4 monthly folds × 3 seeds).
* **Report:** [`reports/final_report.pdf`](reports/final_report.pdf) (Markdown source:
  [`reports/final_report.md`](reports/final_report.md)).

---

## 1. Problem

| | |
|---|---|
| Target | `LATE = 1` if (actual gate departure − scheduled departure) ≥ 15 min, else 0. Cancelled flights are excluded; diverted flights are kept (they left the gate). |
| Checkpoint | T = scheduled departure − 2 h (floored to a 5-min grid). Horizon study: T − 24 h, 6 h, 2 h, 1 h, 30 min. |
| Allowed inputs | the flight's schedule; static identities; anything *observed at or before T* (other flights' departures/arrivals, airport activity, METARs published by T, history of complete earlier days) |
| Forbidden inputs | the flight's own actual departure, taxi, arrival, delay causes; any event after T; statistics fitted on post-T or test data |
| Metrics | ROC-AUC and PR-AUC (Average Precision, AP = Σₙ (Rₙ − Rₙ₋₁) Pₙ), mean ± sd over folds × seeds, plus Brier, log loss, accuracy/precision/recall/F1/balanced accuracy, alert-budget metrics and two novel metrics |

## 2. Data

| Source | Use | Licence |
|---|---|---|
| [BTS Reporting Carrier On-Time Performance](https://www.transtats.bts.gov/) — 12 monthly files of 2025 | flights, schedule, actual times, tail numbers | U.S. Government work, public domain |
| [Iowa Environmental Mesonet ASOS/METAR](https://mesonet.agron.iastate.edu/request/download.phtml) | weather observations (40 airports, UTC) | NOAA/NWS/FAA data, freely redistributed with attribution |
| [`airportsdata`](https://github.com/mborsetti/airportsdata) | IATA → IANA time zone | MIT |

2025 files were downloaded on **2026-11-26** and 2026 files on **2026-11-27**. URL, size, SHA-256 and timestamp of every file are in
[`data/raw/meta/download_manifest.json`](data/raw/meta/download_manifest.json). Data are not committed; see
[`data/README.md`](data/README.md).

## 3. Split design (time only)

| Split | Dates (local scheduled date) | Flights |
|---|---|---|
| Warm-up (history only) | 2025-01-01 – 2025-01-28 | — |
| Development (training) | 2025-01-29 – 2025-12-31 (the whole year 2025) | 2,173,909 |
| **Gap** | **2026-01-01** (excluded everywhere) | — |
| **Test (next year, used once)** | **2026-01-02 – 2026-09-30** (all 2026 months published at download time) | **1,748,813** |

Inside development, expanding-window **forward-chaining** folds each leave one gap day before a monthly validation
window. Tuning folds are T1 = Jun and T2 = Jul; evaluation folds are F1–F4 = Aug–Nov. Hyper-parameters are chosen on
the tuning folds only; the benchmark is measured on the disjoint evaluation folds × seeds {0, 1, 2}.

## 4. Pipeline

```
src/data/download.py      BTS + IEM downloads with provenance manifest
src/data/cleaning.py      UTC time reconstruction, tz validation, cleaning log, LATE target
src/data/weather.py       METAR parsing: ceiling, flight category, phenomena, 3-h trailing aggregates
src/features/             checkpoint features (KeyedWindow exact window sums), audit table, leakage checks
src/models/               splits, preprocessing (fold-fitted), 10 model specs, unified evaluation protocol
src/analysis/             EDA, controlled experiments, SHAP, prediction & test-period analyses
scripts/                  run_pipeline, build_dataset, run_tuning, run_benchmarks, run_extra_analysis,
                          run_final_test, generate_report, make_notebooks
tests/                    target, temporal split, leakage (future invariance + planted-leak control), features
```

**Feature groups (95 features):** schedule & calendar (15), static identity (3), historical rates over complete
earlier days (20), weather at origin/destination (32), real-time airport/carrier/network activity in (T−60, T] and
the "already late" backlog (13), aircraft rotation — inbound leg observed delay / lower bound, projected slack (12).

## 5. Validation results (Aug–Nov 2025, 4 folds × 3 seeds, mean ± sd)

| Model | ROC-AUC | PR-AUC (AP) | Brier |
|---|---|---|---|
| Majority baseline | 0.5000 ± 0.0000 | 0.2172 ± 0.0286 | 0.1710 |
| Decision Tree | 0.8032 ± 0.0087 | 0.6525 ± 0.0347 | 0.1152 |
| Random Forest | 0.8323 ± 0.0073 | 0.6969 ± 0.0327 | 0.1259 |
| Logistic Regression (no PCA) | 0.7871 ± 0.0072 | 0.5608 ± 0.0401 | 0.1309 |
| PCA + Logistic Regression | 0.7856 ± 0.0076 | 0.5573 ± 0.0409 | 0.1317 |
| AdaBoost | 0.8247 ± 0.0071 | 0.6815 ± 0.0328 | 0.1192 |
| Gradient Boosting (sklearn) | 0.8362 ± 0.0070 | 0.7028 ± 0.0323 | 0.1079 |
| XGBoost | 0.8368 ± 0.0070 | 0.7049 ± 0.0320 | 0.1293 |
| **LightGBM (selected)** | **0.8379 ± 0.0069** | **0.7055 ± 0.0325** | **0.1073** |
| CatBoost | 0.8373 ± 0.0067 | 0.7044 ± 0.0319 | 0.1076 |

Full table with all metrics: [`outputs/tables/benchmark_table.md`](outputs/tables/benchmark_table.md); per-run
results: [`outputs/tables/benchmark_runs.csv`](outputs/tables/benchmark_runs.csv).

## 6. Final test: train on 2025, test on 2026 (used once)

Test period **2026-01-02 – 2026-09-30** (first test day 2026-01-02, gap day 2026-01-01),
**1,748,813 flights**, LATE rate 0.257. All models were trained on 2025 only and frozen.

**Pre-registered model: LightGBM**, refit on all 2,173,909 flights of 2025:

| Metric | Test 2026 |
|---|---|
| ROC-AUC | **0.8519** |
| PR-AUC (Average Precision) | **0.7562** (prevalence 0.2565, lift 2.95) |
| Brier score | 0.1152 |
| Precision / recall / F1 at the validation-chosen threshold 0.31 | 0.653 / 0.671 / 0.662 |

Monthly ROC-AUC in 2026 ranges from 0.830 to 0.862. There is no sign of
performance decay over nine months without retraining (see *model ageing* in the report; 95% day-block bootstrap
confidence intervals are in Section 20).

All models under the benchmark protocol (100k training rows sampled from 2025, 3 seeds; ± = seed spread):

| Model | ROC-AUC (test) | PR-AUC (test) | AP lift |
|---|---|---|---|
| Majority baseline | 0.5000 ± 0.0000 | 0.2565 ± 0.0000 | 1.00 |
| Decision Tree | 0.8179 ± 0.0013 | 0.7002 ± 0.0032 | 2.73 |
| Random Forest | 0.8404 ± 0.0004 | 0.7386 ± 0.0007 | 2.88 |
| Logistic Regression (no PCA) | 0.7948 ± 0.0003 | 0.6135 ± 0.0005 | 2.39 |
| PCA + Logistic Regression | 0.7932 ± 0.0005 | 0.6107 ± 0.0002 | 2.38 |
| AdaBoost | 0.8325 ± 0.0001 | 0.7226 ± 0.0011 | 2.82 |
| Gradient Boosting (sklearn) | 0.8445 ± 0.0004 | 0.7434 ± 0.0005 | 2.90 |
| XGBoost | 0.8450 ± 0.0002 | 0.7460 ± 0.0002 | 2.91 |
| LightGBM | 0.8461 ± 0.0005 | 0.7463 ± 0.0006 | 2.91 |
| CatBoost | 0.8454 ± 0.0001 | 0.7454 ± 0.0002 | 2.91 |

**Key findings**

* Two hours before departure, delay is predicted mostly by **delay propagation along the aircraft's rotation**. Removing
  the rotation features costs 0.24 PR-AUC; removing any other feature group costs at most 0.008.
* Predictability rises steeply as departure approaches: validation PR-AUC is 0.53 at T−24 h, 0.71 at T−2 h and
  0.78 at T−30 min.
* Planned volume is not congestion. Realised backlog at the airport is strongly predictive, and scheduled bank size
  is not.
* Thunderstorms and snow roughly double the LATE rate, but their effect is already visible in airport activity by T.
* A 10% alert budget captures 48% of all delay minutes. Hour-long delays are *more* predictable than marginal ones
  (severity-AUC).

## 7. Reproduce

**Important: the repository already contains the original results.** `outputs/`, `reports/` and the executed
`notebooks/` are committed so that they can be read without recomputation. A clone therefore *shows* results
before anything has run. Seeing them does **not** mean they were reproduced. Use the fresh mode below to recompute
everything from nothing and check it against these committed reference results.

**Step-by-step guide for running it on another computer: [`INSTRUCTIONS.md`](INSTRUCTIONS.md).**

### Setup

```bash
git clone https://github.com/Geethika2611/AeroML-Flight-Departure-Delay-Prediction.git
cd AeroML-Flight-Departure-Delay-Prediction
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
```

### Independent reproduction (recomputes everything)

```bash
python -m scripts.run_pipeline --fresh
```

`--fresh` first deletes every generated artefact: tables, figures, report, notebooks, processed data, and also the
final-test lock (`scripts/clean_outputs.py`; preview with `--dry-run`). It then runs every stage: download, build,
EDA, tests, tuning, benchmark, extra analyses, the single final test, report and notebooks. Finally
`scripts/compare_with_reference.py` checks two things against the committed results, which it reads from git:

* **Freshness:** every result file was written *after* the reproduction started, i.e. it was recomputed, not copied.
* **Agreement:** cleaning counts and hub airports must match exactly. ROC-AUC/PR-AUC for every model must match
  within ±0.002 (validation and test) or ±0.004 (ablation and horizon analyses). Multi-threaded tree libraries are
  not bit-identical across machines. The downloaded raw files are compared by SHA-256 with
  `data/raw/meta/download_manifest.json`; if BTS has revised a month since 2026-11-26, the hashes and possibly
  some numbers will differ.

The comparison ends with `N OK, M DIFF` and is saved to `outputs/tables/reproduction_check.csv`. The original
results remain available at any time via `git restore outputs reports notebooks`.

Removing the lock in fresh mode is intended. The lock stops the test period from being reused *during development*.
A fresh reproduction repeats the whole protocol in order (selection on validation data, then exactly one test run).

Runtime on a 16-core / 16 GB workstation: downloads ≈ 15 min, features ≈ 45 min, tuning ≈ 1.5 h, benchmark ≈ 1 h
(sklearn Gradient Boosting dominates), extra analyses ≈ 1.5 h, final test ≈ 50 min. In total ≈ 6–7 h, about 660 MB
of downloads, and at least 16 GB RAM recommended. All seeds are fixed in [`config/config.yaml`](config/config.yaml).

### Quick checks (minutes, no full recompute)

```bash
python -m pytest -q tests                      # 28 tests; needs the processed data (otherwise they are SKIPPED, not passed)
python -m scripts.compare_with_reference       # without a fresh run this reports the results as NOT recomputed
python -m scripts.run_final_test               # refuses: the test period has already been used once
```

`pytest` skips the data-dependent tests when `data/processed/` is empty, which is the case in a fresh clone. Any
`skipped` in the summary line means the data were never built. Run at least
`python -m scripts.run_pipeline --fresh --to tests` (download + build + EDA + tests, ≈ 1.5 h) for a meaningful
test run.

### User interface

**Online (no installation): https://aeroml-delay-predictor.streamlit.app/** It is hosted free on Streamlit
Community Cloud and runs on the demo bundle described below. If nobody has opened it for a while, Streamlit puts it
to sleep. Click *"Yes, get this app back up!"* and it is ready again in about a minute.

Locally:

```bash
streamlit run app/app.py                       # opens http://localhost:8501
```

A Streamlit app on top of the final model. **It runs straight after cloning.** When the pipeline outputs are missing,
it uses the committed demo bundle in `app/demo/` (about 20 MB). The bundle holds the final model and the last 28
days of feature rows (3–30 Sep 2026) together with their stored test predictions. Once the full pipeline has run,
the app uses `outputs/models/final_lightgbm.joblib`, `data/processed/features_T2h.parquet` and the stored
predictions for the whole 2026 test period instead. `python -m scripts.build_app_demo` rebuilds the bundle from
those files. `app/requirements.txt` holds the app's own smaller dependency list, which is used for hosting. It has
three tabs:

* **Predict a flight**: enter the date, time, airline and route of any flight from the 10 hubs, plus what you know
  2 hours before departure: how late the incoming plane is, how busy the airport is, and the weather. You get the
  LATE probability, the decision at the validation-chosen threshold (0.31) and a SHAP explanation. Inputs you leave
  as "Don't know" are filled with typical values from the last 28 days of data. This is a what-if tool, because the
  app has no live data feeds.
* **Check a past flight (2026)**: pick a real test-period flight to see the model's stored prediction next to what
  actually happened, with the same explanation.
* **How this works**: a short description of the model and how to read the results.

## 8. Repository layout

```
app/                        Streamlit user interface (app.py) and its prediction helpers (predictor.py)
config/config.yaml          all settings (dates, folds, caps, seeds, checkpoints)
data/                       raw/ (downloads, not committed), processed/ (parquet, not committed), README
docs/assignment/            the assignment brief
notebooks/01..06            executed walkthroughs: data, EDA, cleaning, features & audit, benchmark, extra analysis
outputs/figures/            all figures used in the report
outputs/tables/             all result tables (benchmark, test, ablation, horizon, ...)
outputs/experiments/        tuning results, best params, model selection, run log (runs.jsonl)
reports/                    final_report.pdf / .md
src/, scripts/, tests/      code
```

## 9. Limitations (short)

BTS stores the tail number that *actually* flew. Same-day aircraft swaps decided after T therefore leak slightly into
the rotation features; the ablation quantifies the dependence. The timing of cancellations is unknown. Congestion counts
cover reporting carriers only. Weather uses observations, not forecasts. The study covers one year and ten hubs.
Details are in Section 22 of the report.

## 10. References

See the report's reference list (BTS, IEM, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, and the methodological
references on temporal validation and leakage).
