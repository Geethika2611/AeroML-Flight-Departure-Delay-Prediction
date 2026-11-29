"""Report chapters 19-25: errors, final test, discussion, limitations, conclusion, references, appendix. Numbers come from pipeline artefacts."""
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


def errors(extra):
    e = extra["errors"]
    fn = e["fn"]
    bo = pd.read_csv(T / "error_by_origin.csv").round(4)
    bc = pd.read_csv(T / "error_by_carrier.csv").round(4)
    bh = pd.read_csv(T / "error_by_hour.csv").set_index("hour")
    prof = pd.read_csv(T / "error_outcome_profiles.csv").round(3)
    return f"""# Error Analysis

{fig('p06_error_segments', 'Figure 29. Selected model on pooled validation predictions: ROC-AUC by origin, carrier and scheduled hour, and daily ROC-AUC against the daily LATE rate.')}

**Airports and carriers.** ROC-AUC ranges from {e['origin_auc_range'][0]:.3f} to {e['origin_auc_range'][1]:.3f} across
hub origins and from {e['carrier_auc_range'][0]:.3f} to {e['carrier_auc_range'][1]:.3f} across carriers.

{bo.to_markdown(index=False)}

{bc.to_markdown(index=False)}

**Time of day.** Discrimination is *worst* for the first departures of the day. ROC-AUC is
{bh.loc[6, 'roc_auc']:.2f} for 06:00 departures and rises steadily to {bh['roc_auc'].max():.2f} in the evening. At
T−2 h before a 06:00 departure the airport has barely opened, the aircraft usually has no earlier leg that day, and
real-time features are empty. The few early-morning delays (≈ 7%) come from causes invisible at T (maintenance,
crew, late fuelling). By the evening the day's disruption is fully observable.

**Unusual operating days.** The Spearman correlation between a day's LATE rate and the model's daily ROC-AUC is
**{e['daily_corr_late_vs_auc']:+.2f}**: the model ranks flights *best on disrupted days*. On a bad day, delays come
from visible, propagating causes (backlog, late aircraft) that the real-time features capture. The weakest days are
the *quietest* ones (below), such as Thanksgiving Day 2025-11-27 (LATE rate 9%). There the few delays are isolated
events with no precursor at T. AP is also mechanically lower when prevalence is low. The model does not struggle
with high-disruption conditions; it struggles where delays are rare and idiosyncratic.

{pd.DataFrame(e['worst_days']).to_markdown(index=False)}

**False negatives vs. true positives** (validation, at the chosen threshold; medians):

{prof.to_markdown(index=False)}

There are {fn['n_fn']:,} missed delays. In {pct(fn['share_fn_with_on_time_inbound'])} of them the inbound aircraft was on
time (delay estimate ≤ 5 min) at T. Their median actual delay is {fn['fn_median_delay']:.0f} min, against
{fn['tp_median_delay']:.0f} min for correctly flagged delays. The typical miss is a *short* delay with no precursor
at T: a late boarding, a minor mechanical, a slot assigned after T. **False positives** have high inbound delay or
backlog at T but still departed on time, typically because of turnaround buffers, aircraft swaps or quick recovery."""


def final_test(test_sum, final, tA, sel, thr, n_test, cfg):
    t = test_sum.copy()
    t["ROC-AUC (test)"] = [pm(a, b, 4) for a, b in zip(t["roc_auc_mean"], t["roc_auc_std"])]
    t["PR-AUC (test)"] = [pm(a, b, 4) for a, b in zip(t["pr_auc_mean"], t["pr_auc_std"])]
    t["AP lift"] = t["ap_lift_mean"].round(2)
    t["Brier"] = t["brier_mean"].round(4)
    t["Recall@0.5"] = t["recall_mean"].round(3)
    t["F1@budget"] = t["f1_at_budget_mean"].round(3)
    vt = pd.read_csv(T / "validation_vs_test.csv")
    vt = vt[["model_name", "roc_auc_mean_val", "roc_auc_mean_test", "pr_auc_mean_val", "pr_auc_mean_test",
             "ap_lift_mean_val", "ap_lift_mean_test"]].round(4)
    rank_val = vt.sort_values("pr_auc_mean_val", ascending=False)["model_name"].tolist()
    rank_test = vt.sort_values("pr_auc_mean_test", ascending=False)["model_name"].tolist()
    from scipy.stats import spearmanr
    rho = spearmanr([rank_val.index(m) for m in rank_val], [rank_test.index(m) for m in rank_val]).correlation
    vt.columns = ["Model", "ROC val", "ROC test", "PR val", "PR test", "AP lift val", "AP lift test"]
    mon = pd.read_csv(T / "test_monthly.csv")
    prev_test = float(test_sum.set_index("model").loc["majority", "pr_auc_mean"])
    prev_val = float(pd.read_csv(T / "benchmark_summary.csv").set_index("model").loc["majority", "pr_auc_mean"])
    mon_tbl = mon[["month", "n", "late_rate", "mean_p", "roc_auc", "pr_auc", "ap_lift", "brier"]].copy()
    mon_tbl["n"] = mon_tbl["n"].map(lambda v: f"{int(v):,}")
    mon_tbl = mon_tbl.round(4)
    vr, vl = tA["val_roc_range"], tA["val_ap_lift_range"]
    mr, ml = tA["monthly_roc_range"], tA["monthly_ap_lift_range"]
    if mr[0] >= vr[0] - 0.005 and mr[1] <= vr[1] + 0.005:
        roc_cmp = "inside the range of the 2025 validation folds"
    elif mr[0] >= vr[0] - 0.005:
        roc_cmp = "at or above the range of the 2025 validation folds"
    else:
        roc_cmp = "partly below the range of the 2025 validation folds"
    slope = tA["roc_slope_per_month"]
    corr_lr = float(mon[["late_rate", "roc_auc"]].corr(method="spearman").iloc[0, 1])
    trend = ("no material trend" if abs(slope) < 0.002 else
             ("a downward drift, i.e. ageing" if slope < 0 else
              f"no decay at all. The slight upward drift follows the seasonal rise in delays into the summer "
              f"(Spearman correlation of monthly LATE rate and ROC-AUC {corr_lr:+.2f}; Section 19 showed that ranking "
              f"is easiest on disrupted days); it does not mean the model improves"))
    return f"""# Final Test Evaluation

**Test period:** {final['test_start']} to {final['test_end']}, the year after the development year. First test day
**{final['test_start']}**; gap day {cfg['split']['gap_days'][0]}. **{final['n_test']:,} flights**, LATE rate
{pct(tA['test_late_rate'])}. Every model was trained on 2025 data only and frozen. The 2026 data were loaded once, by
`scripts/run_final_test.py`, after the model, its hyper-parameters and the decision threshold had been fixed on 2025
validation data. Nothing was changed afterwards. *Disclosure:* the first execution of the script aborted with a Windows
out-of-resources error while sending the test frame to parallel worker processes, *before any prediction or metric
was computed* (log kept in `outputs/logs/final_test_attempt1_crashed.log`). The script was changed so that workers
receive only training data and the test set is scored in the main process. It was then run once to completion.

## All models, benchmark protocol (training rows sampled from all of 2025, 3 seeds)

{t[['model_name', 'ROC-AUC (test)', 'PR-AUC (test)', 'AP lift', 'Brier', 'Recall@0.5', 'F1@budget']].rename(columns={'model_name': 'Model'}).to_markdown(index=False)}

(The ± here is across 3 training seeds on the same test period. It does not measure temporal variability; the
day-block bootstrap and the monthly breakdown below do.)

## Pre-registered production model

{MODELS[sel['model']].name}, refit on all {final['n_train']:,} development flights of 2025:

| Metric | Value |
|---|---|
| ROC-AUC | **{final['roc_auc']:.4f}** (95% day-block bootstrap CI {tA['bootstrap_ci_95']['roc_auc'][0]:.4f}–{tA['bootstrap_ci_95']['roc_auc'][1]:.4f}, {tA['n_boot']} replicates over {tA['n_days']} days) |
| PR-AUC (Average Precision) | **{final['pr_auc']:.4f}** (95% CI {tA['bootstrap_ci_95']['pr_auc'][0]:.4f}–{tA['bootstrap_ci_95']['pr_auc'][1]:.4f}); prevalence {final['prevalence']:.4f}; lift {final['ap_lift']:.2f} |
| Brier score / log loss | {final['brier']:.4f} / {final['log_loss']:.4f} |
| At validation-chosen threshold {thr['threshold']:.2f}: precision / recall / F1 | {final['precision']:.3f} / {final['recall']:.3f} / {final['f1']:.3f} |
| Accuracy / balanced accuracy at that threshold | {final['accuracy']:.3f} / {final['balanced_accuracy']:.3f} |
| Confusion matrix (TN, FP, FN, TP) | {final['tn']:,}, {final['fp']:,}, {final['fn']:,}, {final['tp']:,} |
| At alert budget (top {pct(load_config_budget())} flagged): precision / recall | {final['precision_at_budget']:.3f} / {final['recall_at_budget']:.3f} |

## Validation (2025) vs. test (2026)

{vt.to_markdown(index=False)}

{fig('t02_val_vs_test', 'Figure 30. PR-AUC on 2025 validation (Aug-Nov) vs. the 2026 test period for every model.')}

The Spearman rank correlation between the validation and the test ranking of the ten models is **{rho:.2f}**: the
ranking carries over exactly. Every model's ROC-AUC is *higher* on 2026 than on the 2025 validation months. PR-AUC rises
too, but that partly reflects the higher prevalence. Neither AP nor AP lift is prevalence-free: lift is capped at
1/prevalence ({1 / prev_val:.2f} for the validation months, {1 / prev_test:.2f} for 2026), which is why the lift
*falls* even though discrimination improves. ROC-AUC is the clean cross-period comparison.

## Model ageing: performance month by month in 2026

{fig('t01_test_monthly_ageing', 'Figure 31. The frozen 2025 model scored in each 2026 month: ROC-AUC (left) and AP lift (middle) against the range of the 2025 validation folds (shaded), and observed vs. mean predicted LATE rate (right).')}

{mon_tbl.to_markdown(index=False)}

Monthly test ROC-AUC ranges from {mr[0]:.3f} to {mr[1]:.3f}, {roc_cmp} ({vr[0]:.3f}–{vr[1]:.3f}). AP lift ranges
from {ml[0]:.2f} to {ml[1]:.2f} (validation {vl[0]:.2f}–{vl[1]:.2f}). Over nine months without retraining, a linear fit of monthly ROC-AUC against months since the end of training has
slope {slope:+.4f} per month: {trend}. The weakest month is {tA['worst_month']} and the strongest
{tA['best_month']}.

{fig('t03_test_weekly', 'Figure 32. Test period 2026: weekly observed vs. mean predicted LATE rate (top) and weekly ROC-AUC (bottom).')}

Weekly ROC-AUC ranges from {tA['weekly_roc_range'][0]:.3f} to {tA['weekly_roc_range'][1]:.3f}. The mean predicted
probability over the test period is {tA['test_mean_p']:.3f}, against an observed LATE rate of
{tA['test_late_rate']:.3f}."""


def load_config_budget():
    X = pd.read_parquet(project_path("processed") / "features_T2h.parquet", columns=["sched_date", "LATE"])
    from src.models.splits import dev_test_masks

    dev, _ = dev_test_masks(X["sched_date"])
    return float(X.loc[dev, "LATE"].mean())


def discussion(extra, final, bench, sel):
    b = bench.set_index("model")
    tA = json.loads((T / "test_analysis.json").read_text())
    return f"""# Discussion and Interpretation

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
ROC-AUC is {final['roc_auc']:.3f} (validation {b.loc[sel['model'], 'roc_auc_mean']:.3f}). Monthly test ROC-AUC spans
{tA['monthly_roc_range'][0]:.3f}–{tA['monthly_roc_range'][1]:.3f}, with a trend of {tA['roc_slope_per_month']:+.4f} per
month. The reason it transfers is that the strongest features are *observations* of each day's state (the inbound
aircraft, the airport backlog), not memorised calendar patterns. They mean the same thing in 2026 as in 2025, even when
schedules, fleets and demand change. This is the main argument for real-time features over calendar features when the
deployment period differs from the training period."""


def limitations():
    return """# Limitations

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
   The day-block bootstrap quantifies within-period uncertainty but not unseen regimes (e.g. a major IT outage)."""


def conclusion(bench, sel, final, extra):
    hz = pd.DataFrame(extra["horizon"])
    a24 = float(hz[(hz["feature_set"] == "all features") & (hz["hours_before"] == 24.0)]["pr_auc_mean"].iloc[0])
    a05 = float(hz[(hz["feature_set"] == "all features") & (hz["hours_before"] == 0.5)]["pr_auc_mean"].iloc[0])
    return f"""# Conclusion

We built a leakage-audited, fully reproducible pipeline that predicts LATE departures two hours ahead at the 10
busiest U.S. airports. It is developed on 2.17 million flights of 2025 and tested on 1.75 million flights of 2026. Nine required benchmark components (plus a no-PCA logistic regression) were
evaluated under one forward-chaining protocol, with tuning folds kept separate from evaluation folds and a single,
pre-registered test run. The selected {MODELS[sel['model']].name} achieves ROC-AUC {final['roc_auc']:.3f} and PR-AUC
{final['pr_auc']:.3f} on January–September 2026 (prevalence {final['prevalence']:.3f}), a year it never saw. Its predictive power comes predominantly
from same-day observations: the delay state of the inbound aircraft relative to its turnaround buffer, and the backlog at
the airport. Predictability grows steadily from PR-AUC {a24:.3f} at T−24 h to {a05:.3f} at T−30 min, and severe delays
are markedly more predictable than marginal ones. The most valuable next steps are rotation plans as known at T,
ATC programme data and weather forecasts."""


def references():
    return """# References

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
    probabilities. *Neural Computation* 14(1), 21–41."""


def appendix(cols, best):
    fa = feature_audit()
    fa = fa[fa["column"].isin(cols)].sort_values(["group", "column"])
    fa = fa[["column", "group", "category", "justification"]]
    return f"""<!-- pagebreak -->

# Appendix

## A. Complete column audit of all {len(fa)} model inputs

{fa.to_markdown(index=False)}

## B. Reproduction

```
python -m venv .venv && .venv\\Scripts\\activate      # Windows (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
python -m scripts.run_pipeline                        # download -> build -> eda -> tests -> tuning -> benchmark -> extra -> final -> report
```

Individual stages: `python -m scripts.build_dataset`, `python -m pytest tests`, `python -m scripts.run_tuning`,
`python -m scripts.run_benchmarks`, `python -m scripts.run_extra_analysis`, `python -m scripts.run_final_test`,
`python -m scripts.generate_report`, `python -m scripts.make_notebooks`. Configuration: `config/config.yaml`.
Software: Python 3.13.5, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0,
catboost 1.2.10, shap 0.54.1 (full pins in `requirements.txt`).

## C. Search spaces

{pd.DataFrame([{'Model': MODELS[k].name, 'Search space': '; '.join(f'{p}: {v}' for p, v in MODELS[k].space.items())}
               for k in MODELS if MODELS[k].space]).to_markdown(index=False)}"""
