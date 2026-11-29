"""Report chapters 16-18: benchmark results, model comparison, extra analysis. Numbers come from pipeline artefacts."""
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


def results(bench, runs):
    tbl = (T / "benchmark_table.md").read_text(encoding="utf-8")
    fold = runs.pivot_table(index="model_name", columns="fold", values=["roc_auc", "pr_auc"], aggfunc="mean")
    order = bench["model_name"].tolist()
    fr = []
    for m in order:
        r = {"Model": m}
        for f in ["F1", "F2", "F3", "F4"]:
            r[f"{f} ROC"] = f"{fold.loc[m, ('roc_auc', f)]:.3f}"
            r[f"{f} PR"] = f"{fold.loc[m, ('pr_auc', f)]:.3f}"
        fr.append(r)
    seed = runs.groupby(["model_name", "seed"])["pr_auc"].mean().unstack()
    seed = seed.loc[order].round(4).reset_index()
    seed.columns = ["Model"] + [f"seed {c} PR-AUC (4-fold mean)" for c in seed.columns[1:]]
    return f"""# Benchmark Results

Validation results on the four evaluation folds (August–November 2025), 4 folds × 3 seeds = 12 runs per model, with an
identical protocol for every model. Mean ± standard deviation across the 12 runs. "@0.5" metrics use the default
threshold. "@budget" flags the top-k% riskiest flights (k = training LATE rate). Fit and predict times are wall-clock
seconds per run (single-threaded learners ran as 12 parallel processes; multi-threaded learners used all 16 cores).

{tbl}

## Fold-level results

{pd.DataFrame(fr).to_markdown(index=False)}

## Seed-level results

{seed.to_markdown(index=False)}

The full per-run table (model × fold × seed, all metrics) is in `outputs/tables/benchmark_runs.csv`. Every run is
also logged with its parameters and timestamp in `outputs/experiments/runs.jsonl`.

{fig('p01_roc_pr_curves', 'Figure 13. ROC and precision-recall curves of all models on the pooled validation predictions (Aug-Nov, seed 0; AUC / AP in the legend).')}

{fig('p02_calibration', 'Figure 14. Reliability diagram and expected calibration error (ECE) on pooled validation predictions.')}"""


def comparison(bench, sel, extra):
    b = bench.set_index("model")
    st = pd.DataFrame(extra["stability"])
    order = b.drop("majority").sort_values("pr_auc_mean", ascending=False)
    top = order.index[:4].tolist()
    lines = "\n".join(f"| {i + 1} | {b.loc[k, 'model_name']} | {b.loc[k, 'pr_auc_mean']:.4f} | {b.loc[k, 'roc_auc_mean']:.4f} | "
                      f"{b.loc[k, 'brier_mean']:.4f} | {b.loc[k, 'fit_seconds_mean']:.0f} |"
                      for i, k in enumerate(order.index))
    stab = st[["name", "pr_auc_mean", "sd_total", "sd_between_folds", "sd_within_fold_seeds", "worst_fold_pr_auc",
               "mean", "min", "max"]].rename(columns={"name": "Model", "pr_auc_mean": "PR-AUC", "sd_total": "sd (12 runs)",
               "sd_between_folds": "sd between folds", "sd_within_fold_seeds": "sd between seeds",
               "worst_fold_pr_auc": "worst fold", "mean": "mean rank", "min": "best rank", "max": "worst rank"})
    stab = stab.sort_values("PR-AUC", ascending=False).round(4)
    ece = extra["curves"]["ece"]
    pc = pd.read_csv(T / "paired_comparison.csv")
    pc["model"] = pc["model"].map(lambda k: MODELS[k].name)
    pc = pc.sort_values("d_pr_auc_mean")
    pc_tbl = pd.DataFrame({
        f"{sel['model_name']} vs.": pc["model"],
        "mean ΔPR-AUC": pc["d_pr_auc_mean"].map(lambda v: f"{v:+.4f}"),
        "sd of Δ": pc["d_pr_auc_sd"].map(lambda v: f"{v:.4f}"),
        "PR-AUC wins": pc["pr_wins"].astype(str) + "/" + pc["n_pairs"].astype(str),
        "mean ΔROC-AUC": pc["d_roc_auc_mean"].map(lambda v: f"{v:+.4f}"),
        "ROC-AUC wins": pc["roc_wins"].astype(str) + "/" + pc["n_pairs"].astype(str),
    }).to_markdown(index=False)
    return f"""# Model Comparison

| Rank | Model | PR-AUC | ROC-AUC | Brier | Fit s |
|---|---|---|---|---|---|
{lines}

**Selection.** The final model is **{sel['model_name']}**, the model with the highest mean validation PR-AUC. It
also has the highest ROC-AUC and the lowest Brier score. A paired comparison over the 12 fold-seed runs confirms it
(each pair shares the same validation month and training sample, so the large shared month effect cancels):

{pc_tbl}

*Transparency note on a rule revision.* Before the benchmark we wrote a selection rule (v1) with a tie-break: among
models within one *unpaired* standard deviation of the best, choose the lowest standard deviation. Applied to the
results, v1 selected sklearn Gradient Boosting, because its sd was 0.0005 lower. That sd is almost entirely the
month-to-month variation that all models share (Figure 15), so the tie-break rewarded noise. It overrode a model that
is better in 12 of 12 paired runs. We therefore revised the rule (v2: highest mean PR-AUC, confirmed by paired
comparison) **using validation results only**, before the test period had ever been loaded. The superseded selection
is kept in `outputs/experiments/selected_model_v1_superseded.json`. The final choice was written to
`selected_model.json` at {sel['selected_utc']} UTC (sha256 `{sel['sha256'][:16]}…`). The test results of *every*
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
  calibration error {ece['random_forest']:.3f} and {ece['xgboost']:.3f}) and the worst Brier scores among the ensembles,
  even though their ranking metrics are excellent (Figure 14). AdaBoost's scores are compressed toward 0.5, a known
  property of exponential-loss boosting (ECE {ece['adaboost']:.3f}). LightGBM, sklearn GB, CatBoost and the single tree
  are well calibrated out of the box (ECE ≤ {max(ece['lightgbm'], ece['gradient_boosting'], ece['catboost'], ece['decision_tree']):.3f}). Threshold-free ranking metrics are therefore the right
  basis for the comparison. Probabilities, if used directly, should be recalibrated.

## Stability across folds and seeds

{fig('p08_stability_folds', 'Figure 15. PR-AUC by model and validation month (mean of 3 seeds).')}

{stab.to_markdown(index=False)}

The variance decomposition is clear. The **between-fold** standard deviation (month-to-month) is an order of magnitude
larger than the **between-seed** standard deviation for every model. September, the most punctual month (LATE rate
18.5%), has the lowest PR-AUC, because AP scales with prevalence. Rankings are nonetheless stable: the same models
occupy the top ranks in every fold-seed run. Model choice matters much less than the operational regime of the
month."""


def extra_analysis(extra):
    hz = pd.DataFrame(extra["horizon"])
    ab = pd.DataFrame(extra["ablation"])
    sh = extra["shap"]
    nm = extra["novel_metrics"]
    cw = extra["congestion_weather"]
    pr = extra["propagation"]
    im = pd.DataFrame(extra["imbalance"])
    lc = pd.DataFrame(extra["learning_curve"])

    def hzv(fs, h, m="pr_auc_mean"):
        return float(hz[(hz["feature_set"] == fs) & (hz["hours_before"] == h)][m].iloc[0])

    def abv(v, m="pr_auc_mean"):
        return float(ab[ab["variant"] == v][m].iloc[0])

    full_pr = abv("cumulative +aircraft")
    ab_prev = float(pd.read_csv(T / "ablation_runs.csv")["prevalence"].mean())
    hz_tbl = hz.copy()
    hz_tbl["checkpoint"] = hz_tbl["hours_before"].map(lambda h: f"T-{h:g}h" if h >= 1 else "T-30m")
    hz_tbl = hz_tbl.pivot_table(index="checkpoint", columns="feature_set", values="pr_auc_mean", sort=False)
    hz_tbl = hz_tbl.reindex(["T-24h", "T-6h", "T-2h", "T-1h", "T-30m"]).round(4).reset_index()
    ab_tbl = ab[["variant", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "pr_auc_std", "delta_pr_vs_full"]].round(4)
    shap_top = pd.Series(sh["shap_top15"]).round(4).reset_index()
    shap_top.columns = ["feature", "mean |SHAP|"]
    imp_df = pd.DataFrame(sh["importance_by_group"])
    imp_rot_lo, imp_rot_hi = float(imp_df.loc["aircraft"].min()), float(imp_df.loc["aircraft"].max())
    imp = imp_df.round(3).reset_index().rename(columns={"index": "group"})
    im_tbl = im[["variant", "roc_auc_mean", "pr_auc_mean", "brier_mean", "precision_mean", "recall_mean", "f1_mean"]].round(4)
    cap = pd.DataFrame(nm["capture"]).T.round(4).reset_index().rename(columns={"index": "model"})
    cap["model"] = cap["model"].map(lambda k: MODELS[k].name if k in MODELS else k)
    sev = pd.DataFrame(nm["severity_auc"]).T.round(4).reset_index().rename(columns={"index": "model"})
    sev["model"] = sev["model"].map(lambda k: MODELS[k].name if k in MODELS else k)
    sev.columns = ["model"] + [f"AUC ≥{c} min" for c in sev.columns[1:]]
    lcr = pd.read_csv(T / "learning_curve.csv")
    lcr["size"] = lcr["cap"].where(lcr["cap"] > 0, 10**9)
    lcm = lcr.groupby("size")[["roc_auc", "pr_auc"]].mean()
    lc_10k, lc_100k, lc_full = lcm.loc[10_000], lcm.loc[100_000], lcm.loc[10**9]
    lc_tbl = lcr.pivot_table(index="size", columns="fold", values="pr_auc").round(4).reset_index()
    lc_tbl["size"] = lc_tbl["size"].map(lambda s: "full window" if s == 10**9 else f"{int(s):,}")
    lc_tbl.columns = ["training rows"] + [f"PR-AUC {c}" for c in lc_tbl.columns[1:]]
    weather = pd.DataFrame(cw["weather"])
    backlog = pd.DataFrame(cw["backlog"])
    bank = pd.DataFrame(cw["sched_bank"])
    sel_key = json.loads((project_path("experiments") / "selected_model.json").read_text())["model"]
    sel_name = MODELS[sel_key].name
    cap_sel = nm["capture"][sel_key]
    sev_sel = nm["severity_auc"][sel_key]
    w = weather.set_index("state")["obs"].astype(float)
    return f"""# Extra Analysis and Visualizations

All analyses in this section use development data only (evaluation folds F1–F4 or their training windows). The workhorse
is LightGBM with its tuned configuration under the exact benchmark protocol (4 folds × 3 seeds, same training budget),
unless stated otherwise. For each analysis we state the research question, method, result and limitations.

## A. Information horizon: how predictable is a delay, and when?

*Question.* How does predictive power change as the checkpoint approaches departure, and which information drives
the change? *Method.* We rebuilt all features at T = 24 h, 6 h, 2 h, 1 h and 30 min before departure and trained
three feature sets at each: all features; all minus aircraft rotation; and all minus aircraft rotation and real-time
activity (what can be known without watching today's operation).

{fig('x01_information_horizon', 'Figure 16. ROC-AUC and PR-AUC against the checkpoint (mean ± sd over 4 folds × 3 seeds) for three feature sets.')}

{hz_tbl.to_markdown(index=False)}

*Result.* With all features, PR-AUC rises from **{hzv('all features', 24.0):.3f}** at T−24 h and
{hzv('all features', 6.0):.3f} at T−6 h to **{hzv('all features', 2.0):.3f}** at T−2 h,
{hzv('all features', 1.0):.3f} at T−1 h and **{hzv('all features', 0.5):.3f}** at T−30 min. The largest single step
is between T−6 h and T−2 h ({hzv('all features', 2.0) - hzv('all features', 6.0):+.3f}): that is when most inbound
aircraft are flying, or have flown, their previous leg, so its delay becomes observable. Without real-time and
rotation information the curve is almost flat ({hzv('without real-time + aircraft', 24.0):.3f} →
{hzv('without real-time + aircraft', 0.5):.3f}). Schedules and history do not change as departure approaches, and the
small rise comes from the weather report and the day boundary of the historical rates. Real-time activity alone adds a
gap that widens toward departure ({hzv('without aircraft rotation', 0.5) - hzv('without real-time + aircraft', 0.5):+.3f}
at T−30 min). The rotation group adds by far the most: {hzv('all features', 2.0) - hzv('without aircraft rotation', 2.0):+.3f}
at T−2 h and {hzv('all features', 0.5) - hzv('without aircraft rotation', 0.5):+.3f} at T−30 min.

Even at T−24 h, the rotation group adds {hzv('all features', 24.0) - hzv('without aircraft rotation', 24.0):+.3f}.
At that horizon almost no inbound leg has flown, so this value comes from the *scheduled* rotation structure:
turnaround length, number of earlier legs and position in the day. *Limitation.* That signal is only legitimate if the
day-ahead tail assignment equals the recorded one (Section 10). The future-invariance test holds tail assignments fixed,
so it cannot detect this kind of leakage. The rotation-free curve is therefore the conservative reading of what is
predictable a day ahead.

## B. Feature-group ablation: which information carries the signal?

*Method.* At T−2 h, the same protocol with (i) each group alone, (ii) groups added cumulatively, (iii) each group left
out.

{fig('x02_feature_group_ablation', 'Figure 17. Feature-group ablation at T-2h: each group alone, cumulative addition, and leave-one-group-out (PR-AUC, mean ± sd; dashed line = prevalence).')}

{ab_tbl.to_markdown(index=False)}

*Result.* One group dominates. The **aircraft rotation** group alone reaches PR-AUC {abv('only aircraft'):.3f}, which is
{pct(abv('only aircraft') / full_pr, 0)} of the full model's {full_pr:.3f}. Removing it costs
**{abv('all minus aircraft') - full_pr:+.3f}** PR-AUC, while removing any other single group costs at most
{-ab[ab['variant'].str.startswith('all minus') & (ab['variant'] != 'all minus aircraft')]['delta_pr_vs_full'].min():.3f}.
The next strongest group alone is **real-time airport/network** activity ({abv('only realtime'):.3f}), followed by
historical rates ({abv('only history'):.3f}), weather ({abv('only weather'):.3f}), schedule ({abv('only schedule'):.3f}) and
static identity ({abv('only static'):.3f}; random = {ab_prev:.3f}). The cumulative build-up shows the same picture.
Schedule → static → history → weather → real-time climbs steadily from {abv('cumulative +schedule'):.3f} to
{abv('cumulative +realtime'):.3f}, and then adding the aircraft rotation jumps to {full_pr:.3f}.

Two conclusions follow. (i) **Delay at T−2 h is mostly predicted by delay propagation along the aircraft's
rotation**: whether the inbound aircraft is already late, and whether its turnaround buffer can absorb it. This agrees
with BTS's own cause attribution (late aircraft is the largest cause, Figure 6). (ii) The other groups are largely
**redundant with each other**. Today's airport delays already encode the weather and the time of day, and historical
rates encode identity. So each matters little *given the others*, even though each carries signal on its own.
*Limitations.* Ablation measures marginal contribution given the other groups, not causal effect. Because the
rotation group is so dominant, the recorded-tail caveat (Section 10) matters: the model without rotation features
(PR-AUC {abv('all minus aircraft'):.3f}) is a strict lower bound that does not depend on the tail assignment at all.

## C. Explainability (SHAP) and cross-model agreement

*Method.* TreeSHAP for LightGBM trained on fold F4's training window, explaining 20,000 random flights from F4's
validation month (November 2025; no test data). Group-level native importances from four other models are compared on
the same rows.

{fig('m03_shap_summary', 'Figure 18. SHAP summary (top 20 features) for LightGBM on November 2025 validation flights.')}

{fig('m04_shap_groups', 'Figure 19. Total mean |SHAP| per information group.')}

{shap_top.to_markdown(index=False)}

{fig('m05_shap_dependence', 'Figure 20. SHAP dependence for four mechanisms: projected inbound slack, inbound delay (observed or lower bound), already-late share at the origin, and scheduled hour.')}

The dependence plots show interpretable mechanisms. Projected slack near or below zero (the inbound aircraft cannot
arrive in time) raises the log-odds by up to +3.7, by far the largest single effect. Inbound delay has a
threshold-then-saturation shape matching Figure 7. The already-late share at the origin acts as a step function: little
effect below ≈ 25%, then a jump. The most instructive panel is the scheduled hour. *Conditional on the real-time and
rotation features* its effect is tiny (|SHAP| < 0.15) and even turns slightly negative late in the evening. The steep
raw gradient of Figure 2 (7% → 35% LATE across the day) is therefore almost entirely the day's *accumulated delay*,
which the model observes directly, not an effect of the clock itself.

{fig('m06_shap_individual', 'Figure 21. Individual explanations: a confidently predicted delay (left) and a missed delay (right).')}

The confident true positive (left) is driven by an inbound aircraft that had left its previous gate 86 minutes late,
which leaves a projected slack of −24 minutes, on top of a congested origin. The missed delay (right) is a regional
flight to a small airport (Fort Dodge, Iowa) that left 50 minutes late. Its inbound aircraft had left 4 minutes *early*,
the projected slack was 88 minutes, and the origin and carrier showed no lateness at T. The rarely served destination
pushed the risk down further. Nothing observable at T pointed to the delay. Such cases are the *unpredictable-at-T*
delays (Section 19).

{fig('m07_importance_comparison', 'Figure 22. Share of importance by information group across models (normalised).')}

{imp.to_markdown(index=False)}

All five models rank the **aircraft-rotation** group first ({imp_rot_lo:.0%}–{imp_rot_hi:.0%} of importance) and
real-time activity second. This agrees with the ablation. The models differ in how much weight they put on the static
and historical groups. Native importances of one-hot models scatter weight across many dummy columns, and
impurity importance is biased toward high-cardinality inputs, so SHAP is the more reliable reference.

## D. Airport congestion

*Question.* Is the LATE probability related to congestion observed at T? *Method.* Binned observed LATE rate and the
selected model's mean prediction, pooled validation predictions.

{fig('p07_congestion_weather', 'Figure 23. Observed LATE rate (blue) and mean predicted probability (green) by origin backlog at T (left), scheduled departure bank size (middle) and origin weather state (right).')}

{backlog.to_markdown(index=False)}

The **already-late share** at the origin (flights scheduled in the past two hours that are known to be late at T) is a
very strong congestion signal, with LATE rates rising from {pct(float(backlog['obs'].iloc[0]))} to
{pct(float(backlog['obs'].iloc[-1]))} across its bins. *Scheduled* volume, by contrast, shows essentially no association:
the LATE rate stays between {pct(bank['obs'].astype(float).min())} and {pct(bank['obs'].astype(float).max())} across
quintiles of scheduled departures in the ±30-minute bank. Hubs are scheduled to handle their own banks, so *planned*
volume is not congestion. *Realised* congestion (a growing backlog) is what predicts delay. The model's mean
predictions track the observed rates in every bin (good conditional calibration).

## E. Weather impact

{weather.to_markdown(index=False)}

*Result.* Flight category on its own barely matters. The LATE rate is {pct(w.get('VFR', float('nan')))} in VFR and
{pct(w.get('LIFR', float('nan')))} in LIFR (low ceilings / visibility), because airports at these hubs routinely
operate instrument approaches. **Convective and winter weather are different.** With a thunderstorm reported at the
origin in the previous 3 hours the LATE rate is {pct(w.get('Thunder (3h)', float('nan')))}, and with snow it is
{pct(w.get('Snow (3h)', float('nan')))}, more than twice the base rate. The model tracks the thunderstorm effect but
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

{fig('p09_propagation_absorption', 'Figure 24. Observed P(LATE) by inbound departure delay (observed by T) and scheduled turnaround.')}

*Result.* For inbound delays ≥ 15 min (n = {pr['n']:,}), P(LATE) is {pct(pr['p_late_covered'])} when the buffer covers
the delay and {pct(pr['p_late_not_covered'])} when it does not, an absorption ratio of **{pr['absorption_ratio']:.2f}**.
Long scheduled turnarounds absorb inbound delay; short turns pass it on almost one-for-one. This explains why the
model's single most important feature is the *projected slack* rather than the inbound delay itself.

## G. Class imbalance

*Question.* Does re-weighting or resampling the minority class help? *Method.* Same protocol: no weighting;
`is_unbalance` (inverse-frequency weights); `scale_pos_weight` = 2; random undersampling of the majority class to 1:1
**inside the training fold**, with probabilities corrected back to the original prior.

{im_tbl.to_markdown(index=False)}

*Result.* Ranking quality (ROC-AUC, PR-AUC) is essentially unchanged by weighting. Weighting moves probability mass
upward, which raises recall at 0.5 at the cost of precision and markedly worsens the Brier score. Undersampling with
prior correction recovers calibration but loses some information from discarded rows. With a 24% positive rate,
imbalance is a *threshold-choice* problem, not a learning problem: train unweighted and pick the operating point
explicitly (analysis H).

## H. Operational threshold analysis

{fig('p03_thresholds', 'Figure 25. Precision, recall, F1 and share flagged against the threshold (left); cost-optimal threshold as a function of the cost ratio of a missed delay to a false alarm (right). Validation predictions only.')}

The F1-maximising threshold on pooled validation predictions is **{extra['thresholds']['threshold']:.2f}**. This
operating point was fixed *before* the test run (`threshold_selection.json`). A temporal-transfer check chooses the
threshold on F1–F3 and applies it to F4. It gives F1 = {extra['thresholds']['transfer_experiment']['F4_f1_at_transferred']:.3f},
against an oracle {extra['thresholds']['transfer_experiment']['F4_f1_oracle']:.3f} on F4, so the threshold transfers well.
In a cost view, if missing a delay costs r times a false alarm, the optimal threshold falls from
{extra['thresholds']['cost_optimal_thresholds']['1']:.2f} (r = 1) to {extra['thresholds']['cost_optimal_thresholds']['10']:.2f}
(r = 10). An airline that cares mainly about catching delays should flag far more flights than the F1 point suggests.

{fig('p04_confusion_matrices', 'Figure 26. Confusion matrices of the selected model at thresholds 0.5 and the validation-chosen F1 threshold.')}

## I. Novel metrics: delay-minute capture and severity-AUC

AP treats a 16-minute and a 4-hour delay the same, but operationally they are very different. We propose two
complementary metrics:

* **Delay-minute capture @k**: the share of all positive delay minutes in the evaluation set that falls on the top-k%
  highest-risk flights. A random ranker captures k%, and an oracle that sorts by true delay is the upper bound.
* **Severity-AUC**: the ROC-AUC of the *same* scores for detecting delays of at least 30/60/120/180 minutes.

{fig('p05_novel_delay_capture_severity', 'Figure 27. Delay-minute capture curves (left) and severity-AUC (right) on pooled validation predictions.')}

{cap.to_markdown(index=False)}

{sev.to_markdown(index=False)}

*Result.* Flagging the riskiest 10% of flights with {sel_name} captures **{pct(cap_sel['at_10pct'])} of all delay
minutes** (random: 10%), and flagging the top 24% (the base rate) captures **{pct(cap_sel['at_24pct'])}**. Severity-AUC
*rises* from {sev_sel['15']:.3f} at 15 min to a peak of {sev_sel['60']:.3f} at 60 min, and then eases slightly
({sev_sel['180']:.3f} at 180 min) while staying above the 15-minute level. Although the models were trained only on the
15-minute label, they separate hour-long delays *better* than marginal ones. Such delays usually come from disruptions
already visible at T (a very late inbound aircraft, an airport backlog), while 15–30-minute delays are closer to noise.
The slight decline for multi-hour delays is consistent with their more idiosyncratic causes (maintenance, crew
time-outs) and with aircraft swaps. The single-tree and linear models show the steepest severity gains, which
indicates that even coarse models capture the "big disruption" signal and lose ground mainly on mild delays.

## J. Learning curve: what does the training budget cost?

{fig('x03_learning_curve', 'Figure 28. Validation PR-AUC of LightGBM against the number of training rows (folds F3, F4).')}

{lc_tbl.to_markdown(index=False)}

PR-AUC keeps improving with more data, but slowly (roughly logarithmically): each doubling of the training rows adds
less than the previous one. Training on the full window (1.6–1.8 million rows) instead of the 100,000-row benchmark
budget adds **{lc_full['pr_auc'] - lc_100k['pr_auc']:+.3f} PR-AUC** and **{lc_full['roc_auc'] - lc_100k['roc_auc']:+.3f}
ROC-AUC** (mean of F3 and F4), at about 11× the fitting time. Going from 10,000 to 100,000 rows gains
{lc_100k['pr_auc'] - lc_10k['pr_auc']:+.3f}. The budget affects all models equally, so
*rankings* are not biased by it, and the production model is refit on all development rows. The model is limited by the
information available at T, not by data volume."""
