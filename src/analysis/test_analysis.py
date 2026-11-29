"""Analyses of the single final test run (2026). Read-only: uses the saved test predictions and test
metrics written by ``scripts/run_final_test.py``; nothing is re-fitted and no decision is changed.

* Day-block bootstrap confidence intervals (flights on the same day are correlated, so whole days are
  resampled).
* Model ageing: performance of the frozen 2025 model in each 2026 month, i.e. as the distance from the
  training period grows, without any retraining.
* Weekly observed vs. predicted LATE rate and weekly ROC-AUC.
* Validation-vs-test comparison for every model.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.utils.config import project_path
from src.utils.plotting import INK2, PALETTE, plt, save


def _metrics(d: pd.DataFrame) -> pd.Series:
    return pd.Series({"n": len(d), "late_rate": d["LATE"].mean(), "mean_p": d["p"].mean(),
                      "roc_auc": roc_auc_score(d["LATE"], d["p"]), "pr_auc": average_precision_score(d["LATE"], d["p"]),
                      "brier": brier_score_loss(d["LATE"], d["p"])})


def run(n_boot: int = 500) -> dict:
    exp = project_path("experiments")
    tab = project_path("tables")
    feat = pd.read_parquet(project_path("processed") / "features_T2h.parquet",
                           columns=["fid", "sched_date", "LATE", "dep_delay", "origin", "carrier"])
    pred = pd.read_parquet(exp / "predictions" / "test_final.parquet").merge(feat, on="fid")
    final = json.loads((tab / "test_final_model.json").read_text())
    y, p = pred["LATE"].to_numpy(), pred["p"].to_numpy()

    # ---- day-block bootstrap
    codes, uniq = pd.factorize(pred["sched_date"])
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uniq)))
    ends = np.r_[starts[1:], len(order)]
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(n_boot):
        days = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[d]:ends[d]] for d in days])
        boots.append((roc_auc_score(y[idx], p[idx]), average_precision_score(y[idx], p[idx])))
    b = np.array(boots)
    ci = {"roc_auc": [float(np.percentile(b[:, 0], 2.5)), float(np.percentile(b[:, 0], 97.5))],
          "pr_auc": [float(np.percentile(b[:, 1], 2.5)), float(np.percentile(b[:, 1], 97.5))]}

    # ---- model ageing by month
    pred["month"] = pred["sched_date"].dt.to_period("M")
    monthly = pred.groupby("month").apply(_metrics, include_groups=False)
    monthly["ap_lift"] = monthly["pr_auc"] / monthly["late_rate"]
    monthly["months_after_training"] = np.arange(1, len(monthly) + 1)
    monthly.index = monthly.index.astype(str)
    monthly.round(5).to_csv(tab / "test_monthly.csv")
    val = pd.read_csv(tab / "benchmark_runs.csv")
    val = val[val["model"] == final["model"]].groupby("fold")[["roc_auc", "pr_auc", "prevalence"]].mean()
    val["ap_lift"] = val["pr_auc"] / val["prevalence"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    x = np.arange(len(monthly))
    labels = [m[5:] + "/26" for m in monthly.index]
    axes[0].plot(x, monthly["roc_auc"], marker="o", color=PALETTE[0], label="test month (frozen 2025 model)")
    axes[0].axhspan(val["roc_auc"].min(), val["roc_auc"].max(), color=PALETTE[0], alpha=0.12,
                    label="range over 2025 validation folds")
    axes[0].set(title="ROC-AUC by test month", ylabel="ROC-AUC")
    axes[1].plot(x, monthly["ap_lift"], marker="o", color=PALETTE[0])
    axes[1].axhspan(val["ap_lift"].min(), val["ap_lift"].max(), color=PALETTE[0], alpha=0.12)
    axes[1].set(title="AP lift (PR-AUC / prevalence) by test month", ylabel="AP lift")
    axes[2].plot(x, monthly["late_rate"], marker="o", color=PALETTE[0], label="observed LATE rate")
    axes[2].plot(x, monthly["mean_p"], marker="o", color=PALETTE[1], label="mean predicted P(LATE)")
    axes[2].set(title="Calibration-in-the-large by test month", ylabel="Rate")
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.set_xlabel("Test month (months after end of training: 1 ... %d)" % len(monthly))
    axes[0].legend(fontsize=8, loc="lower left")
    axes[2].legend(fontsize=8)
    fig.suptitle("Model ageing: the frozen model trained on 2025, scored month by month in 2026", fontweight="bold")
    fig.tight_layout()
    save(fig, "t01_test_monthly_ageing")
    slope = float(np.polyfit(monthly["months_after_training"], monthly["roc_auc"], 1)[0])

    # ---- weekly view
    pred["week"] = pred["sched_date"].dt.to_period("W-SUN").dt.start_time
    weekly = pred.groupby("week").apply(_metrics, include_groups=False)
    weekly = weekly[weekly["n"] >= 5000]
    weekly.round(5).to_csv(tab / "test_weekly.csv")
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)
    axes[0].plot(weekly.index, weekly["late_rate"], marker="o", ms=3, color=PALETTE[0], label="observed LATE rate")
    axes[0].plot(weekly.index, weekly["mean_p"], marker="o", ms=3, color=PALETTE[1], label="mean predicted P(LATE)")
    axes[0].set(title="Test period 2026: weekly observed vs. predicted LATE rate", ylabel="Rate")
    axes[0].legend()
    axes[1].plot(weekly.index, weekly["roc_auc"], marker="o", ms=3, color=PALETTE[0])
    axes[1].axhline(final["roc_auc"], color=INK2, ls="--", lw=1)
    axes[1].text(weekly.index[0], final["roc_auc"] + 0.003, f"pooled {final['roc_auc']:.3f}", fontsize=8, color=INK2)
    axes[1].set(title="Weekly ROC-AUC on the test period", ylabel="ROC-AUC")
    save(fig, "t03_test_weekly")

    # ---- validation vs test for every model
    vs = pd.read_csv(tab / "benchmark_summary.csv")
    ts = pd.read_csv(tab / "test_summary.csv")
    vcols = ["roc_auc_mean", "pr_auc_mean", "ap_lift_mean"]
    tcols = ["roc_auc_mean", "roc_auc_std", "pr_auc_mean", "pr_auc_std", "ap_lift_mean", "brier_mean"]
    cmp = (vs[["model", "model_name", *vcols]].rename(columns={c: f"{c}_val" for c in vcols})
           .merge(ts[["model", *tcols]].rename(columns={c: f"{c}_test" for c in tcols}), on="model"))
    cmp["roc_gap"] = cmp["roc_auc_mean_test"] - cmp["roc_auc_mean_val"]
    cmp.to_csv(tab / "validation_vs_test.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    c = cmp[cmp["model"] != "majority"].sort_values("pr_auc_mean_val")
    yy = np.arange(len(c))
    ax.scatter(c["pr_auc_mean_val"], yy, color=PALETTE[0], label="validation 2025 (Aug-Nov, 4 folds x 3 seeds)",
               zorder=3)
    ax.errorbar(c["pr_auc_mean_test"], yy, xerr=c["pr_auc_std_test"], fmt="o", color=PALETTE[1], capsize=2,
                label="test 2026 (Jan-Sep, 3 seeds)", zorder=3)
    ax.set_yticks(yy, c["model_name"])
    ax.set(title="PR-AUC: validation vs. final test", xlabel="PR-AUC (Average Precision)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "t02_val_vs_test")

    out = {"bootstrap_ci_95": ci, "n_boot": n_boot, "n_days": int(len(uniq)),
           "monthly_roc_range": [float(monthly["roc_auc"].min()), float(monthly["roc_auc"].max())],
           "monthly_ap_lift_range": [float(monthly["ap_lift"].min()), float(monthly["ap_lift"].max())],
           "roc_slope_per_month": slope,
           "val_roc_range": [float(val["roc_auc"].min()), float(val["roc_auc"].max())],
           "val_ap_lift_range": [float(val["ap_lift"].min()), float(val["ap_lift"].max())],
           "worst_month": str(monthly["roc_auc"].idxmin()), "best_month": str(monthly["roc_auc"].idxmax()),
           "weekly_roc_range": [float(weekly["roc_auc"].min()), float(weekly["roc_auc"].max())],
           "test_mean_p": float(p.mean()), "test_late_rate": float(y.mean())}
    (tab / "test_analysis.json").write_text(json.dumps(out, indent=2))
    return out
