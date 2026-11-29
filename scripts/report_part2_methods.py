"""Report chapters 9-15: checkpoint, feature audit, features, splits, models, tuning, PCA. Numbers come from pipeline artefacts."""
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


def checkpoint():
    return """# Prediction Checkpoint and Information Availability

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

The same code, folds, seeds and model are used at every checkpoint. Only `hours_before` changes."""


def audit(cols, groups):
    fa = feature_audit()
    fa = fa[fa["column"].isin(cols)]
    counts = fa.groupby(["group", "category"]).size().reset_index(name="features")
    raw = raw_audit()
    return f"""# Feature Audit and Leakage Prevention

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

{raw.to_markdown(index=False)}

## Engineered-feature audit summary

{counts.to_markdown(index=False)}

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
   that script refuses to run a second time (lock file)."""


def features(groups):
    g = {k: len(v) for k, v in groups.items()}
    return f"""# Feature Engineering

Features are computed by `src/features/engineering.py` from the national table at each flight's own checkpoint T.
They use one primitive, `KeyedWindow` (`src/features/historical_features.py`): events are packed into a sorted
`(key, time)` code with cumulative sums, so "sum over events with this key and lo < time ≤ hi" is two binary
searches. The computation is exact and vectorised (2.2 million flights × 95 features in about 2.5 minutes), and it
cannot see outside its window.

| Group | # | Examples | Category |
|---|---|---|---|
| Schedule & calendar | {g['schedule']} | cyclic departure time, weekday, days to nearest federal holiday, scheduled block time, distance, *scheduled speed* (schedule padding), scheduled departures/arrivals at origin and destination within ±30 min, carrier share of the origin bank | known-in-advance |
| Static identity | {g['static']} | carrier, origin, destination (native categorical / one-hot) | static |
| Historical rates | {g['history']} | LATE rate and mean delay over the previous 1/7/28 complete days for origin, carrier×origin, carrier, route, flight number, origin×hour, departures from the destination airport, this aircraft | observed-by-T |
| Weather | {g['weather']} | origin & destination METAR: visibility, ceiling, wind, gust, precipitation, FAA flight category, thunderstorm/snow/freezing/fog flags, 3-hour trailing worst values, observation age | observed-by-T |
| Real-time airport/network | {g['realtime']} | departures and their late share/mean delay at origin and destination in (T−60, T]; carrier and national late share in (T−60, T]; *already-late* share and count of origin flights scheduled in (T−120, T−15]; arrivals and arrival delay at origin | observed-by-T |
| Aircraft rotation | {g['aircraft']} | scheduled turnaround, legs flown earlier, chain consistency; whether the inbound leg has departed/arrived by T, its delay if observed or else its observable lower bound max(0, T − sched); projected inbound slack; delay two legs back | known-in-advance + observed-by-T |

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
  Hyper-parameters were not re-tuned; they had been selected with the defective feature on the tuning folds."""


def split(fold_rows, cfg, n_dev, n_test, late_dev, late_test):
    return f"""# Temporal Hold-out and Validation Design

{fig('x00_split_timeline', 'Figure 10. Split design: expanding training windows, one gap day before every validation month, tuning folds (Jun, Jul) disjoint from evaluation folds (Aug-Nov), and the final 2026 test period after a gap day.')}

{pd.DataFrame(fold_rows).to_markdown(index=False)}

* **Final hold-out.** The test period is **{cfg['split']['test_start']} to {cfg['split']['test_end']}** (local scheduled
  date), **{n_test:,} flights**, LATE rate {pct(late_test)}. Development data end on {cfg['split']['dev_end']}, and
  **{cfg['split']['gap_days'][0]} is a full gap day** that is excluded from every split. The modelling frame
  contains no row dated on the gap day (asserted in `tests/test_temporal_split.py`). The gap keeps flights of the last
  development day, including late-night and overnight departures, apart from flights of the first test day. The test
  period is the **next year** after the development year, as far as published (nine months). The model is trained on
  all of 2025 and frozen, so the test measures exactly what a deployment would see: winter, spring and summer
  operations of a year the model has never seen. It also allows a *model-ageing* analysis (Section 20).
* **Forward-chaining folds.** Each fold trains on all development days from {cfg['split']['model_start']} up to the day
  before its gap day, skips one day, and validates on the next calendar month. The training windows expand, so every
  validation month is strictly in the future of its training data.
* **Tuning vs. evaluation folds.** Hyper-parameters are chosen on **T1 (June)** and **T2 (July)** only. The
  benchmark is then measured on **F1–F4 (August–November)**, which played no role in tuning. This removes the
  optimistic bias of selecting and scoring on the same folds.
* **Warm-up.** Modelling starts on {cfg['split']['model_start']}, so the 28-day historical windows are fully populated.
* **Seeds.** Each evaluation fold is run with seeds {{0, 1, 2}}. A seed controls the training-row subsample and the
  learner's internal randomness. Results are reported as mean ± standard deviation over the **12 runs (4 folds × 3
  seeds)**. The fold-to-fold and seed-to-seed spreads are separated in Section 18 (they are not independent temporal
  replicates).
* **Training-row budget.** All models train on the same {cfg['benchmark']['train_cap']:,} rows sampled uniformly from
  the fold's training window ({cfg['benchmark']['tuning_train_cap']:,} for tuning). sklearn's exact-split
  `GradientBoostingClassifier` and `AdaBoostClassifier` are single-threaded and would otherwise need many hours per fit.
  The learning-curve analysis (Section 18) measures what this budget costs. The production model is refit on all
  {n_dev:,} development flights.
* **Test protection.** The test period was used once, after the model choice and decision threshold had been written
  to `selected_model.json` and `threshold_selection.json` (with timestamps and a hash)."""


def models(best):
    return """# Model Methodology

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
LATE rate. The budget rule needs no labels and makes models with different calibration comparable."""


def tuning(best):
    dt = json.loads((T / "extra_analysis.json").read_text())["tree"]
    prune = pd.read_csv(T / "dt_pruning_curve.csv")
    dp_full = prune.iloc[0]
    dp_best = prune.loc[prune["val_auc"].idxmax()]
    rows = []
    for k, p in best.items():
        if k == "majority":
            continue
        rows.append({"Model": MODELS[k].name, "Selected hyper-parameters": ", ".join(f"{a}={b}" for a, b in p.items())})
    tun = []
    for k in best:
        f = project_path("experiments") / f"tuning_{k}.csv"
        if f.exists():
            d = pd.read_csv(f)
            tun.append({"Model": MODELS[k].name, "Trials": len(d), "Best tuning PR-AUC": f"{d['pr_auc'].max():.4f}",
                        "Worst": f"{d['pr_auc'].min():.4f}", "Default config PR-AUC":
                            f"{d.loc[d['trial'] == 0, 'pr_auc'].iloc[0]:.4f}" if (d['trial'] == 0).any() else ""})
    return f"""# Hyper-parameter Tuning

**Strategy.** Random search over discrete grids (`scripts/run_tuning.py`; search spaces in `src/models/*.py`). The
default configuration is always trial 0. Budgets are proportional to cost: Decision Tree 30 trials; XGBoost and
LightGBM 16; Random Forest 12; AdaBoost, sklearn GB and CatBoost 10; Logistic Regression a full 5 × 2 grid over C and
class weighting. PCA reuses the tuned LR and searches the number of components (10 values). Each trial is trained on
50,000 rows from the tuning fold's training window and scored on June (T1) and July (T2). The criterion is
**mean PR-AUC**, with ties broken by ROC-AUC. PR-AUC is preferred because it focuses on the minority LATE class.
The number of boosting rounds is a tuned hyper-parameter rather than early-stopped on validation data, so validation
labels never steer the fitting.

{pd.DataFrame(tun).to_markdown(index=False)}

{pd.DataFrame(rows).to_markdown(index=False)}

**Decision-tree depth and pruning.** Figure 11 justifies the tree's configuration. With the tuned leaf size, training
AUC rises monotonically with depth, while validation AUC peaks at depth {dt['argmax_depth'].replace('.0', '')}
({dt['best_depth_val_auc']:.3f}) and then slowly declines: the textbook bias-variance trade-off. Depth 8 is exactly
the value chosen by the random search. A fully grown tree (no depth limit, leaf size 1) has {dp_full['leaves']:,}
leaves, a training AUC of {dp_full['train_auc']:.3f} and a validation AUC of only {dp_full['val_auc']:.3f}: severe
overfitting. Minimal cost-complexity pruning of that tree removes the overfitting. The best α = {dt['best_alpha']:g}
keeps just {dp_best['leaves']} leaves and reaches validation AUC {dt['best_alpha_val_auc']:.3f}, almost the same as the
depth-limited tree. Larger α underfits. Both forms of pruning therefore arrive at the same capacity (a few dozen to a few
hundred leaves). We keep the tuned depth-8 / leaf-100 tree, which has the marginally higher validation score; the
pruned 47-leaf tree is the interpretable alternative.

{fig('m01_decision_tree_depth_pruning', 'Figure 11. Decision tree: training vs. validation ROC-AUC against max_depth (left) and against the cost-complexity parameter of a fully grown tree (right; labels = number of leaves). Tuning fold T2.')}"""


def pca_section(extra):
    p = extra["pca"]
    bench = pd.read_csv(T / "benchmark_summary.csv").set_index("model")
    lr, pc = bench.loc["logreg"], bench.loc["pca_logreg"]
    best = json.loads((project_path("experiments") / "best_params.json").read_text())
    k = best["pca_logreg"]["n_components"]
    cn = p["components_needed"]
    return f"""# PCA and Explained Variance

{fig('m02_pca_explained_variance', 'Figure 12. Left: cumulative explained variance of the standardised design matrix (fold F4 training rows). Right: tuning-fold PR-AUC of PCA(k) + logistic regression vs. the same logistic regression without PCA.')}

After imputation, missing indicators and one-hot encoding, the linear models see **{p['n_inputs']} standardised
inputs**. The spectrum is flat: the first component explains only {pct(p['pc1_var'])}, and reaching 80/90/95/99% of the
variance needs {cn['80%']}/{cn['90%']}/{cn['95%']}/{cn['99%']} components. The leading components are revealing.
PC1 loads almost entirely on the block of *origin-weather missing indicators*
(`{p['top_loadings']['PC1'][0]}`, `{p['top_loadings']['PC1'][1]}`, …), and PC2 on the *destination-weather missing
indicators* (`{p['top_loadings']['PC2'][0]}`, …). These are large groups of perfectly co-varying binary columns, so they
dominate the variance. Only PC3 is the "same-day disruption" direction
({', '.join(p['top_loadings']['PC3'][:4])}). The directions PCA keeps first are therefore about *missingness of
weather data*, not about delays.

Varying the number of retained components (Figure 12, right) shows that predictive performance rises steadily with k,
and the best setting is the largest one tried (n_components = {k}). Any real compression costs accuracy. On the
evaluation folds, PCA + LR scores ROC-AUC {pm(pc['roc_auc_mean'], pc['roc_auc_std'])} and PR-AUC
{pm(pc['pr_auc_mean'], pc['pr_auc_std'])}, against {pm(lr['roc_auc_mean'], lr['roc_auc_std'])} and
{pm(lr['pr_auc_mean'], lr['pr_auc_std'])} for LR without PCA.

**Interpretation.** PCA ranks directions by *variance*, not by *relevance to LATE*. Many weak, independent signals
(weather flags, rare categories, missing indicators) each carry little variance but some predictive information, and
they are the first to be discarded. Regularised logistic regression already handles the correlated real-time features
through its L2 penalty. PCA therefore reduces dimensionality only by giving up information, and it brings no
generalisation benefit here. It does bring faster fitting and decorrelated inputs. Both linear models trail the tree
ensembles by a wide margin, which shows that the signal is strongly non-linear (thresholds on inbound delay,
interactions between slack and delay)."""
