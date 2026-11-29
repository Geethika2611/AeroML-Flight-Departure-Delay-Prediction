"""Controlled experiments for the extra analysis (all on development data, evaluation folds).

Workhorse model: LightGBM with its tuned configuration - the fastest of the strong
learners, so experiments can afford 4 folds x 3 seeds per variant. Every experiment
uses exactly the benchmark protocol (same folds, seeds, training cap).

* information horizon  - the same pipeline at T = 24h, 6h, 2h, 1h, 30min before departure
* feature-group ablation - single groups, cumulative build-up, leave-one-group-out (T-2h)
* class imbalance     - no weighting vs. class weights vs. in-fold undersampling
* learning curve      - how much does the training-row cap cost?
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.engineering import feature_groups, model_columns
from src.models.evaluation import load_dev_frame, run_protocol, run_trials, summarise
from src.models.registry import MODELS
from src.models.splits import make_folds
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger
from src.utils.plotting import INK2, PALETTE, plt, save

log = get_logger(__name__)

HORIZON_TAGS = {24.0: "T24h", 6.0: "T6h", 2.0: "T2h", 1.0: "T1h", 0.5: "T0p5h"}
GROUP_LABEL = {"schedule": "Schedule & calendar", "static": "Static identity", "history": "Historical rates",
               "weather": "Weather", "realtime": "Real-time airport/network", "aircraft": "Aircraft rotation"}


def _lgbm():
    best = json.loads((project_path("experiments") / "best_params.json").read_text())
    return MODELS["lightgbm"], best["lightgbm"]


def _protocol(X, cols, tag, extra, seeds=None, cap=None):
    cfg = load_config()
    spec, params = _lgbm()
    return run_protocol(spec, params, X, cols, make_folds("eval"), seeds or cfg["benchmark"]["seeds"],
                        cap or cfg["benchmark"]["train_cap"], stage=tag, model_key="lightgbm", extra=extra)


# --------------------------------------------------------------------------------------
def horizon() -> pd.DataFrame:
    """Information-horizon curve: predictive power as the checkpoint approaches departure."""
    out = []
    for h, tag in HORIZON_TAGS.items():
        X = load_dev_frame(tag)
        cols = model_columns(X)
        g = feature_groups(cols)
        sets = {
            "all features": cols,
            "without aircraft rotation": [c for c in cols if c not in g["aircraft"]],
            "without real-time + aircraft": [c for c in cols if c not in g["aircraft"] + g["realtime"]],
        }
        for name, cs in sets.items():
            r = _protocol(X, cs, "horizon", {"hours_before": h, "feature_set": name})
            out.append(r)
        del X
    res = pd.concat(out, ignore_index=True)
    res.to_csv(project_path("tables") / "horizon_runs.csv", index=False)
    agg = res.groupby(["feature_set", "hours_before"])[["roc_auc", "pr_auc", "brier"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(project_path("tables") / "horizon_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    for i, (name, d) in enumerate(agg.groupby("feature_set", sort=False)):
        d = d.sort_values("hours_before", ascending=False)
        x = np.arange(len(d))
        for ax, m in zip(axes, ["roc_auc", "pr_auc"]):
            ax.errorbar(x, d[f"{m}_mean"], yerr=d[f"{m}_std"], marker="o", ms=5, capsize=3, color=PALETTE[i],
                        label=name)
            ax.set_xticks(x, [f"T-{h:g}h" if h >= 1 else "T-30m" for h in d["hours_before"]])
    axes[0].set(title="ROC-AUC vs. prediction checkpoint", ylabel="ROC-AUC (mean ± sd, 4 folds x 3 seeds)",
                xlabel="Checkpoint (time before scheduled departure)")
    axes[1].set(title="PR-AUC vs. prediction checkpoint", ylabel="PR-AUC / Average Precision",
                xlabel="Checkpoint (time before scheduled departure)")
    axes[1].legend(loc="upper left", fontsize=8.5)
    save(fig, "x01_information_horizon")
    return agg


# --------------------------------------------------------------------------------------
def ablation() -> pd.DataFrame:
    """Which information sources carry the signal? (T-2h)"""
    X = load_dev_frame("T2h")
    cols = model_columns(X)
    g = feature_groups(cols)
    order = ["schedule", "static", "history", "weather", "realtime", "aircraft"]
    variants = {}
    for k in order:
        variants[f"only {k}"] = g[k]
    cum = []
    for k in order:
        cum = cum + g[k]
        variants[f"cumulative +{k}"] = list(cum)
    for k in order:
        variants[f"all minus {k}"] = [c for c in cols if c not in g[k]]
    out = []
    for name, cs in variants.items():
        out.append(_protocol(X, cs, "ablation", {"variant": name, "n_features": len(cs)}))
    res = pd.concat(out, ignore_index=True)
    res.to_csv(project_path("tables") / "ablation_runs.csv", index=False)
    agg = res.groupby("variant", sort=False)[["roc_auc", "pr_auc"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    full = agg.loc[agg["variant"] == "cumulative +aircraft"].iloc[0]
    agg["delta_pr_vs_full"] = agg["pr_auc_mean"] - full["pr_auc_mean"]
    agg["delta_roc_vs_full"] = agg["roc_auc_mean"] - full["roc_auc_mean"]
    agg.to_csv(project_path("tables") / "ablation_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharex=False)
    prev = res.groupby("fold")["prevalence"].first().mean()
    for ax, prefix, title in [(axes[0], "only ", "Each group alone"),
                              (axes[1], "cumulative +", "Adding groups in order"),
                              (axes[2], "all minus ", "Leave one group out")]:
        d = agg[agg["variant"].str.startswith(prefix)]
        labels = [GROUP_LABEL[v.replace(prefix, "")] for v in d["variant"]]
        if prefix == "cumulative +":
            labels = ["+ " + l for l in labels]
        y = np.arange(len(d))[::-1]
        ax.barh(y, d["pr_auc_mean"], xerr=d["pr_auc_std"], color=PALETTE[0], height=0.6, capsize=2)
        ax.set_yticks(y, labels)
        for yi, v in zip(y, d["pr_auc_mean"]):
            ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=8, color=INK2)
        ax.axvline(prev, color=PALETTE[1], lw=1.2, ls="--")
        ax.set(title=title, xlabel="PR-AUC (mean ± sd)", xlim=(0, 1))
    axes[0].text(prev + 0.01, -0.6, "random = prevalence", color=PALETTE[1], fontsize=8)
    fig.suptitle("Feature-group ablation at T-2h (LightGBM, 4 folds x 3 seeds)", fontweight="bold")
    fig.tight_layout()
    save(fig, "x02_feature_group_ablation")
    return agg


# --------------------------------------------------------------------------------------
def class_imbalance() -> pd.DataFrame:
    """Unweighted vs. class-weighted vs. undersampled training (all inside training folds)."""
    from sklearn.base import BaseEstimator, ClassifierMixin, clone

    class Undersampled(BaseEstimator, ClassifierMixin):
        """Fit on a class-balanced random subsample of the *training* rows, then correct
        the probabilities back to the original prior (Elkan / Saerens prior shift)."""

        def __init__(self, base=None, seed=0):
            self.base, self.seed = base, seed

        def fit(self, X, y):
            y = np.asarray(y)
            rng = np.random.default_rng(self.seed)
            pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
            keep = np.sort(np.r_[pos, rng.choice(neg, size=len(pos), replace=False)])
            self.model_ = clone(self.base).fit(X.iloc[keep], y[keep])
            self.beta_ = len(pos) / len(neg)
            self.classes_ = np.array([0, 1])
            return self

        def predict_proba(self, X):
            p = self.model_.predict_proba(X)[:, 1]
            p = self.beta_ * p / (self.beta_ * p - p + 1)          # undo the sampling prior shift
            return np.c_[1 - p, p]

    spec, params = _lgbm()
    X = load_dev_frame("T2h")
    cols = model_columns(X)
    base = {k: v for k, v in params.items() if k not in ("is_unbalance", "scale_pos_weight")}
    variants = {
        "no weighting": dict(base, is_unbalance=False),
        "is_unbalance (inverse-frequency weights)": dict(base, is_unbalance=True),
        "scale_pos_weight = 2": dict(base, scale_pos_weight=2.0),
    }
    out = []
    for name, p in variants.items():
        out.append(run_protocol(spec, p, X, cols, make_folds("eval"), load_config()["benchmark"]["seeds"],
                                load_config()["benchmark"]["train_cap"], "imbalance", "lightgbm",
                                extra={"variant": name}))
    from src.models.base import ModelSpec

    us = ModelSpec("LightGBM undersampled", "native",
                   lambda p, seed: Undersampled(MODELS["lightgbm"].build(p, seed), seed), base)
    out.append(run_protocol(us, dict(base, is_unbalance=False), X, cols, make_folds("eval"),
                            load_config()["benchmark"]["seeds"], load_config()["benchmark"]["train_cap"], "imbalance",
                            "lightgbm_us", extra={"variant": "undersample majority 1:1 (prior-corrected)"}))
    res = pd.concat(out, ignore_index=True)
    res.to_csv(project_path("tables") / "imbalance_runs.csv", index=False)
    m = ["roc_auc", "pr_auc", "brier", "log_loss", "precision", "recall", "f1", "balanced_accuracy"]
    agg = res.groupby("variant", sort=False)[m].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    agg.to_csv(project_path("tables") / "imbalance_summary.csv", index=False)
    return agg


# --------------------------------------------------------------------------------------
def learning_curve() -> pd.DataFrame:
    """Validation performance vs. number of training rows (folds F3, F4; seed 0)."""
    spec, params = _lgbm()
    X = load_dev_frame("T2h")
    cols = model_columns(X)
    folds = [f for f in make_folds("eval") if f.name in ("F3", "F4")]
    out = []
    for cap in [10_000, 25_000, 50_000, 100_000, 200_000, 400_000, 800_000, None]:
        r = run_protocol(spec, params, X, cols, folds, [0], cap, "learning_curve", "lightgbm",
                         extra={"cap": cap if cap else -1})
        out.append(r)
    res = pd.concat(out, ignore_index=True)
    res.to_csv(project_path("tables") / "learning_curve.csv", index=False)
    agg = res.groupby("n_train")[["roc_auc", "pr_auc"]].mean().reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (fold, d) in enumerate(res.groupby("fold")):
        ax.plot(d["n_train"], d["pr_auc"], marker="o", ms=4, color=PALETTE[i], label=f"PR-AUC, fold {fold}")
    cap = load_config()["benchmark"]["train_cap"]
    ax.axvline(cap, color=INK2, ls="--", lw=1)
    ax.text(cap * 1.05, ax.get_ylim()[0] + 0.005, "benchmark cap", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set(title="Learning curve (LightGBM): validation PR-AUC vs. training rows", xlabel="Training rows (log scale)",
           ylabel="PR-AUC")
    ax.legend()
    save(fig, "x03_learning_curve")
    return agg
