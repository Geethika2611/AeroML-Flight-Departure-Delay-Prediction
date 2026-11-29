"""Analyses of out-of-sample *validation* predictions (evaluation folds F1-F4, seed 0).

Each flight in Aug-Nov 2025 is predicted exactly once by a model trained only on
data before its fold's gap day, so pooled predictions are a fair out-of-time sample.
Nothing here reads the test period.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.features.engineering import model_columns
from src.models.evaluation import load_dev_frame
from src.models.registry import MODELS
from src.utils.config import project_path
from src.utils.logging import get_logger
from src.utils.plotting import INK2, PALETTE, plt, save

log = get_logger(__name__)


def load_predictions() -> pd.DataFrame:
    """Wide table: fid, fold, LATE, dep_delay, context columns, one probability column per model."""
    d = project_path("experiments") / "predictions"
    frames = [pd.read_parquet(f) for f in sorted(d.glob("eval_*.parquet"))]
    long = pd.concat(frames)
    wide = long.pivot_table(index=["fid", "fold"], columns="model", values="p").reset_index()
    X = load_dev_frame("T2h")
    ctx = ["fid", "sched_date", "LATE", "dep_delay", "carrier", "origin", "dest", "dep_hour", "prev_dep_delay_est",
           "inbound_slack_est", "has_prev_leg", "sched_turn_min", "prev_dep_observed", "origin_late_known_frac_120m", "sched_dep_origin_1h",
           "wx_origin_flight_cat", "wx_origin_thunder_any_3h", "wx_origin_snow_any_3h", "wx_origin_gust_kt",
           "wx_origin_vis_mi", "network_late_frac_obs_60m", "origin_late_frac_obs_60m"]
    return wide.merge(X[ctx], on="fid", how="left")


def _models_present(P):
    return [k for k in MODELS if k in P.columns]


def ece(y, p, bins=15) -> float:
    """Expected calibration error with equal-mass bins."""
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


# --------------------------------------------------------------------------------------
def curves(P: pd.DataFrame, selected: str) -> dict:
    y = P["LATE"].to_numpy()
    keys = _models_present(P)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    show = [k for k in keys if k != "majority"]
    # fixed colour per model; 8 slots -> 9 curves need one composite encoding (dashed)
    styles = {k: (PALETTE[i % 8], "-" if i < 8 else "--") for i, k in enumerate(show)}
    for k in show:
        c, ls = styles[k]
        fpr, tpr, _ = roc_curve(y, P[k])
        axes[0].plot(fpr, tpr, color=c, ls=ls, lw=1.4 if k != selected else 2.4,
                     label=f"{MODELS[k].name} ({roc_auc_score(y, P[k]):.3f})")
        pr, rc, _ = precision_recall_curve(y, P[k])
        axes[1].plot(rc, pr, color=c, ls=ls, lw=1.4 if k != selected else 2.4,
                     label=f"{MODELS[k].name} ({average_precision_score(y, P[k]):.3f})")
    axes[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":", label="Majority / random (0.500)")
    axes[1].axhline(y.mean(), color=INK2, lw=0.8, ls=":", label=f"Majority / random ({y.mean():.3f})")
    axes[0].set(title="ROC curves (pooled validation Aug-Nov)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-recall curves (pooled validation)", xlabel="Recall", ylabel="Precision")
    axes[0].legend(fontsize=7, loc="lower right")
    axes[1].legend(fontsize=7, loc="upper right")
    save(fig, "p01_roc_pr_curves")

    # calibration
    fig, ax = plt.subplots(figsize=(6, 4.6))
    eces = {}
    for k in show:
        p = P[k].to_numpy()
        q = np.quantile(p, np.linspace(0, 1, 16))
        idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 14)
        mp = [p[idx == b].mean() for b in range(15)]
        my = [y[idx == b].mean() for b in range(15)]
        eces[k] = ece(y, p)
        c, ls = styles[k]
        ax.plot(mp, my, marker="o", ms=3, color=c, ls=ls, lw=1.2, label=f"{MODELS[k].name} (ECE {eces[k]:.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=":")
    ax.set(title="Reliability diagram (15 equal-mass bins)", xlabel="Mean predicted P(LATE)",
           ylabel="Observed LATE rate")
    ax.legend(fontsize=7)
    save(fig, "p02_calibration")
    return {"ece": eces}


# --------------------------------------------------------------------------------------
def thresholds(P: pd.DataFrame, selected: str) -> dict:
    """Operating-point analysis and the validation-only threshold choice for the final model."""
    y = P["LATE"].to_numpy()
    p = P[selected].to_numpy()
    ts = np.linspace(0.05, 0.95, 91)

    def stats(yy, pp, t):
        f = pp >= t
        tp = (f & (yy == 1)).sum()
        prec = tp / max(1, f.sum())
        rec = tp / max(1, (yy == 1).sum())
        return prec, rec, 2 * prec * rec / max(1e-12, prec + rec), f.mean()

    S = np.array([stats(y, p, t) for t in ts])
    t_f1 = float(ts[np.argmax(S[:, 2])])
    # temporal transfer: choose on F1-F3, apply to F4
    early = P["fold"].isin(["F1", "F2", "F3"]).to_numpy()
    S_e = np.array([stats(y[early], p[early], t) for t in ts])
    t_e = float(ts[np.argmax(S_e[:, 2])])
    S_l = np.array([stats(y[~early], p[~early], t) for t in ts])
    transfer = {"threshold_from_F1_F3": t_e, "F4_f1_at_transferred": float(S_l[np.argmax(S_e[:, 2]), 2]),
                "F4_f1_oracle": float(S_l[:, 2].max()), "F4_oracle_threshold": float(ts[np.argmax(S_l[:, 2])])}
    # cost-sensitive view: cost = c_fn * FN + c_fp * FP, cost ratio r = c_fn / c_fp
    ratios = [1, 2, 3, 5, 10]
    cost_t = {}
    for r in ratios:
        cost = [(r * ((p < t) & (y == 1)).sum() + ((p >= t) & (y == 0)).sum()) for t in ts]
        cost_t[r] = float(ts[int(np.argmin(cost))])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    axes[0].plot(ts, S[:, 0], color=PALETTE[0], label="precision")
    axes[0].plot(ts, S[:, 1], color=PALETTE[1], label="recall")
    axes[0].plot(ts, S[:, 2], color=PALETTE[2], label="F1")
    axes[0].plot(ts, S[:, 3], color=PALETTE[6], ls="--", label="share of flights flagged")
    axes[0].axvline(t_f1, color=INK2, lw=0.8)
    axes[0].text(t_f1 + 0.01, 0.95, f"max-F1 t={t_f1:.2f}", fontsize=8, color=INK2)
    axes[0].set(title=f"Operating points - {MODELS[selected].name} (validation)", xlabel="Decision threshold",
                ylabel="Value")
    axes[0].legend(fontsize=8)
    axes[1].plot(ratios, [cost_t[r] for r in ratios], marker="o", color=PALETTE[0])
    for r in ratios:
        axes[1].text(r, cost_t[r] + 0.015, f"{cost_t[r]:.2f}", ha="center", fontsize=8, color=INK2)
    axes[1].set(title="Cost-optimal threshold vs. cost of a missed delay", xlabel="Cost ratio  c(FN) / c(FP)",
                ylabel="Optimal threshold", xticks=ratios)
    save(fig, "p03_thresholds")
    sel = {"model": selected, "threshold": t_f1, "rule": "maximise F1 on pooled validation predictions (Aug-Nov)",
           "transfer_experiment": transfer, "cost_optimal_thresholds": cost_t}
    (project_path("experiments") / "threshold_selection.json").write_text(json.dumps(sel, indent=2))
    # confusion matrices at 0.5 and at the chosen threshold
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, t in zip(axes, [0.5, t_f1]):
        f = (p >= t).astype(int)
        cm = np.array([[((f == 0) & (y == 0)).sum(), ((f == 1) & (y == 0)).sum()],
                       [((f == 0) & (y == 1)).sum(), ((f == 1) & (y == 1)).sum()]])
        ax.imshow(cm, cmap="Blues")
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() * 0.6 else "black", fontsize=9)
        ax.set_xticks([0, 1], ["pred on-time", "pred LATE"])
        ax.set_yticks([0, 1], ["actual on-time", "actual LATE"])
        ax.set_title(f"threshold {t:.2f}")
    fig.suptitle(f"Confusion matrices - {MODELS[selected].name}, pooled validation", fontweight="bold")
    fig.tight_layout()
    save(fig, "p04_confusion_matrices")
    return sel


# --------------------------------------------------------------------------------------
def delay_capture(P: pd.DataFrame) -> dict:
    """Novel metrics.

    * Delay-minute capture curve: if operations can only act on the top-k% riskiest
      flights, what share of all *delay minutes* (sum of positive delays) do they cover?
      Rewards ranking the long delays first - closer to operational cost than AP.
    * Severity-AUC: ROC-AUC of the same scores for detecting delays >= 15/30/60/120/180 min.
      Do LATE models rank severe delays better than mild ones?
    """
    y = P["LATE"].to_numpy()
    dly = np.clip(P["dep_delay"].to_numpy(), 0, None)
    keys = [k for k in _models_present(P) if k != "majority"]
    ks = np.linspace(0.01, 1, 100)
    shown = {"decision_tree": PALETTE[0], "random_forest": PALETTE[1], "logreg": PALETTE[2], "catboost": PALETTE[6],
             "lightgbm": PALETTE[7]}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    cap = {}
    for i, k in enumerate(keys):
        order = np.argsort(-P[k].to_numpy())
        cum = np.cumsum(dly[order]) / dly.sum()
        vals = cum[(ks * len(order)).astype(int) - 1]
        cap[k] = {"at_10pct": float(vals[9]), "at_24pct": float(vals[23]), "auc": float(np.trapezoid(vals, ks))}
        if k in shown:
            axes[0].plot(ks * 100, vals, color=shown[k], label=MODELS[k].name)
    axes[0].plot(ks * 100, ks, color=INK2, ls=":", label="random")
    order = np.argsort(-dly)
    axes[0].plot(ks * 100, (np.cumsum(dly[order]) / dly.sum())[(ks * len(order)).astype(int) - 1], color=INK2,
                 ls="--", lw=1, label="oracle")
    axes[0].set(title="Delay-minute capture @ alert budget k",
                xlabel="Alert budget k (% of flights flagged)", ylabel="Share of delay minutes captured")
    axes[0].legend(fontsize=7.5)
    sev = {}
    thr = [15, 30, 60, 120, 180]
    for i, k in enumerate(keys):
        sev[k] = [roc_auc_score(P["dep_delay"] >= t, P[k]) for t in thr]
        if k in shown:
            axes[1].plot(thr, sev[k], marker="o", ms=4, color=shown[k], label=MODELS[k].name)
    axes[1].set(title="Severity-AUC (same scores, stricter delay labels)", xlabel="Delay threshold (min)",
                ylabel="ROC-AUC", xticks=thr)
    axes[1].legend(fontsize=7.5)
    save(fig, "p05_novel_delay_capture_severity")
    res = {"capture": cap, "severity_auc": {k: dict(zip(map(str, thr), map(float, v))) for k, v in sev.items()}}
    (project_path("tables") / "novel_metrics.json").write_text(json.dumps(res, indent=2))
    return res


# --------------------------------------------------------------------------------------
def error_analysis(P: pd.DataFrame, selected: str, threshold: float) -> dict:
    y = P["LATE"].to_numpy()
    p = P[selected].to_numpy()

    def seg(col):
        g = P.groupby(col, observed=True)
        rows = []
        for k, d in g:
            if len(d) < 2000 or d["LATE"].nunique() < 2:
                continue
            rows.append({col: k, "n": len(d), "late_rate": d["LATE"].mean(), "roc_auc": roc_auc_score(d["LATE"], d[selected]),
                         "pr_auc": average_precision_score(d["LATE"], d[selected]),
                         "ap_lift": average_precision_score(d["LATE"], d[selected]) / d["LATE"].mean(),
                         "mean_p": d[selected].mean()})
        return pd.DataFrame(rows)

    by_origin, by_carrier = seg("origin"), seg("carrier")
    P = P.assign(hour=P["dep_hour"].astype(int))
    by_hour = seg("hour")
    by_origin.to_csv(project_path("tables") / "error_by_origin.csv", index=False)
    by_carrier.to_csv(project_path("tables") / "error_by_carrier.csv", index=False)
    by_hour.to_csv(project_path("tables") / "error_by_hour.csv", index=False)
    # daily performance vs. daily disruption
    daily = P.groupby("sched_date").apply(lambda d: pd.Series({
        "late_rate": d["LATE"].mean(), "roc_auc": roc_auc_score(d["LATE"], d[selected]),
        "pr_auc": average_precision_score(d["LATE"], d[selected]), "mean_p": d[selected].mean()}), include_groups=False)
    daily.to_csv(project_path("tables") / "error_by_day.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    o = by_origin.sort_values("roc_auc")
    axes[0, 0].barh(o["origin"], o["roc_auc"], color=PALETTE[0], height=0.6)
    axes[0, 0].set(title="ROC-AUC by hub origin", xlim=(0.7, 0.9), xlabel="ROC-AUC")
    o = by_carrier.sort_values("roc_auc")
    axes[0, 1].barh(o["carrier"], o["roc_auc"], color=PALETTE[0], height=0.6)
    axes[0, 1].set(title="ROC-AUC by carrier", xlim=(0.7, 0.92), xlabel="ROC-AUC")
    axes[1, 0].plot(by_hour["hour"], by_hour["roc_auc"], marker="o", ms=4, color=PALETTE[0], label="ROC-AUC")
    axes[1, 0].plot(by_hour["hour"], by_hour["ap_lift"] / by_hour["ap_lift"].max() * by_hour["roc_auc"].max(),
                    color=PALETTE[1], alpha=0)  # keep axis single-scale; lift reported in table
    axes[1, 0].set(title="ROC-AUC by scheduled departure hour", xlabel="Local hour", ylabel="ROC-AUC")
    axes[1, 1].scatter(daily["late_rate"], daily["roc_auc"], s=14, color=PALETTE[0])
    for dt, r in daily.nsmallest(3, "roc_auc").iterrows():
        axes[1, 1].annotate(dt.strftime("%b %d"), (r["late_rate"], r["roc_auc"]), xytext=(4, 0),
                            textcoords="offset points", fontsize=8, color=INK2)
    axes[1, 1].set(title="Daily ROC-AUC vs. daily LATE rate", xlabel="Daily LATE rate", ylabel="Daily ROC-AUC")
    fig.suptitle(f"Where is {MODELS[selected].name} less reliable? (validation Aug-Nov)", fontweight="bold")
    fig.tight_layout()
    save(fig, "p06_error_segments")
    corr = float(daily[["late_rate", "roc_auc"]].corr(method="spearman").iloc[0, 1])

    # false negatives vs. true positives: what did the model see?
    f = p >= threshold
    grp = np.select([f & (y == 1), ~f & (y == 1), f & (y == 0)], ["TP", "FN", "FP"], "TN")
    prof_cols = ["prev_dep_delay_est", "inbound_slack_est", "origin_late_known_frac_120m", "dep_hour",
                 "network_late_frac_obs_60m", "wx_origin_flight_cat", "dep_delay"]
    prof = P.assign(outcome=grp).groupby("outcome")[prof_cols].median()
    prof["share"] = pd.Series(grp).value_counts(normalize=True)
    prof.to_csv(project_path("tables") / "error_outcome_profiles.csv")
    fn = P[~f & (y == 1)]
    fn_info = {"n_fn": int(len(fn)), "share_fn_with_on_time_inbound": float((fn["prev_dep_delay_est"] <= 5).mean()),
               "fn_median_delay": float(fn["dep_delay"].median()),
               "tp_median_delay": float(P[f & (y == 1)]["dep_delay"].median()),
               "share_fn_first_leg": float((fn["has_prev_leg"] == 0).mean() + ((fn["inbound_slack_est"] > 600).mean()))}
    return {"daily_corr_late_vs_auc": corr, "worst_days": daily.nsmallest(5, "roc_auc").round(3).reset_index()
            .astype(str).to_dict("records"), "fn": fn_info, "origin_auc_range": [float(by_origin["roc_auc"].min()),
            float(by_origin["roc_auc"].max())], "carrier_auc_range": [float(by_carrier["roc_auc"].min()),
            float(by_carrier["roc_auc"].max())]}


# --------------------------------------------------------------------------------------
def congestion_weather(P: pd.DataFrame, selected: str) -> dict:
    """Observed P(LATE) (and the model's mean prediction) across congestion and weather states."""
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    # (a) congestion backlog observed at T
    b = pd.cut(P["origin_late_known_frac_120m"], [-0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0],
               labels=["<=5%", "5-10%", "10-20%", "20-30%", "30-50%", ">50%"])
    g = P.groupby(b, observed=True).agg(obs=("LATE", "mean"), pred=(selected, "mean"), n=("LATE", "size"))
    x = np.arange(len(g))
    axes[0].bar(x - 0.18, g["obs"], width=0.36, color=PALETTE[0], label="observed LATE rate")
    axes[0].bar(x + 0.18, g["pred"], width=0.36, color=PALETTE[2], label="mean predicted P(LATE)")
    axes[0].set_xticks(x, g.index)
    axes[0].set(title="Origin backlog at T: share of flights in\n(T-120, T-15] already known late",
                ylabel="P(LATE)", xlabel="Already-late share at origin")
    axes[0].legend(fontsize=8)
    out["backlog"] = g.round(4).reset_index().astype(str).to_dict("records")
    # (b) scheduled bank intensity
    b = pd.qcut(P["sched_dep_origin_1h"], 5, duplicates="drop")
    g = P.groupby(b, observed=True).agg(obs=("LATE", "mean"), pred=(selected, "mean"))
    x = np.arange(len(g))
    axes[1].bar(x - 0.18, g["obs"], width=0.36, color=PALETTE[0])
    axes[1].bar(x + 0.18, g["pred"], width=0.36, color=PALETTE[2])
    axes[1].set_xticks(x, [f"{int(i.left)}-{int(i.right)}" for i in g.index])
    axes[1].set(title="Scheduled departures at origin (+/-30 min)", xlabel="Scheduled departures (quintiles)",
                ylabel="P(LATE)")
    out["sched_bank"] = g.round(4).reset_index().astype(str).to_dict("records")
    # (c) weather states
    cat = P["wx_origin_flight_cat"].map({0: "VFR", 1: "MVFR", 2: "IFR", 3: "LIFR"})
    state = np.where(P["wx_origin_thunder_any_3h"] == 1, "Thunder (3h)",
                     np.where(P["wx_origin_snow_any_3h"] == 1, "Snow (3h)", cat))
    g = P.assign(state=state).groupby("state").agg(obs=("LATE", "mean"), pred=(selected, "mean"), n=("LATE", "size"))
    g = g[g["n"] >= 300].reindex([s for s in ["VFR", "MVFR", "IFR", "LIFR", "Snow (3h)", "Thunder (3h)"] if s in g.index])
    x = np.arange(len(g))
    axes[2].bar(x - 0.18, g["obs"], width=0.36, color=PALETTE[0])
    axes[2].bar(x + 0.18, g["pred"], width=0.36, color=PALETTE[2])
    axes[2].set_xticks(x, [f"{s}\nn={n:,}" for s, n in zip(g.index, g["n"])], fontsize=8)
    axes[2].set(title="Origin weather at T (latest METAR)", ylabel="P(LATE)")
    out["weather"] = g.round(4).reset_index().astype(str).to_dict("records")
    fig.suptitle("Congestion and weather: observed LATE rate vs. model's mean prediction (validation)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "p07_congestion_weather")
    return out


# --------------------------------------------------------------------------------------
def stability() -> dict:
    """Variance decomposition of benchmark runs: across folds vs. across seeds; rank stability."""
    runs = pd.read_csv(project_path("tables") / "benchmark_runs.csv")
    runs = runs[runs["model"] != "majority"]
    rows = []
    for k, d in runs.groupby("model", sort=False):
        fold_means = d.groupby("fold")["pr_auc"].mean()
        seed_sd = d.groupby("fold")["pr_auc"].std().mean()
        rows.append({"model": k, "name": d["model_name"].iloc[0], "pr_auc_mean": d["pr_auc"].mean(),
                     "sd_total": d["pr_auc"].std(), "sd_between_folds": fold_means.std(),
                     "sd_within_fold_seeds": seed_sd, "worst_fold_pr_auc": fold_means.min()})
    st = pd.DataFrame(rows)
    ranks = runs.groupby(["fold", "seed"]).apply(lambda d: d.set_index("model")["pr_auc"].rank(ascending=False),
                                                 include_groups=False)
    rank_stats = ranks.agg(["mean", "min", "max"]).T
    st = st.merge(rank_stats, left_on="model", right_index=True)
    st.to_csv(project_path("tables") / "stability.csv", index=False)
    fm = runs.pivot_table(index="model_name", columns="fold", values="pr_auc", aggfunc="mean")
    fm = fm.loc[st.sort_values("pr_auc_mean")["name"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    im = ax.imshow(fm.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(fm.shape[1]), [f"{c} ({m})" for c, m in zip(fm.columns, ["Aug", "Sep", "Oct", "Nov"])])
    ax.set_yticks(range(fm.shape[0]), fm.index)
    ax.grid(False)
    for i in range(fm.shape[0]):
        for j in range(fm.shape[1]):
            ax.text(j, i, f"{fm.values[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if fm.values[i, j] > np.nanpercentile(fm.values, 70) else "black")
    fig.colorbar(im, ax=ax, label="PR-AUC (mean of 3 seeds)")
    ax.set_title("Fold-level PR-AUC: the month matters more than the model", fontweight="bold")
    save(fig, "p08_stability_folds")
    return st.round(4).to_dict("records")


# --------------------------------------------------------------------------------------
def propagation(P: pd.DataFrame, selected: str) -> dict:
    """Delay absorption: how much scheduled turnaround buffer neutralises an inbound delay?

    For flights whose inbound aircraft had already departed by T, cross the observed inbound
    delay with the scheduled turnaround buffer. A novel summary metric, the *absorption
    ratio*, is the observed LATE probability when buffer >= inbound delay divided by that
    when buffer < inbound delay (for inbound delays >= 15 min).
    """
    d = P[(P["prev_dep_observed"] == 1) & P["sched_turn_min"].between(20, 600)].copy()
    d["inb"] = pd.cut(d["prev_dep_delay_est"], [-60, 0, 15, 30, 60, 120, 2000],
                      labels=["<=0", "0-15", "15-30", "30-60", "60-120", ">120"])
    d["turn"] = pd.cut(d["sched_turn_min"], [20, 40, 60, 90, 150, 600],
                       labels=["20-40", "40-60", "60-90", "90-150", "150-600"])
    piv = d.pivot_table(index="turn", columns="inb", values="LATE", aggfunc="mean", observed=True)
    cnt = d.pivot_table(index="turn", columns="inb", values="LATE", aggfunc="size", observed=True)
    piv = piv.where(cnt >= 200)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    im = ax.imshow(piv.values, cmap="Blues", vmin=0, vmax=0.9, aspect="auto", origin="lower")
    ax.set_xticks(range(piv.shape[1]), piv.columns)
    ax.set_yticks(range(piv.shape[0]), piv.index)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5,
                        color="white" if v > 0.55 else "black")
    fig.colorbar(im, ax=ax, label="Observed P(LATE)")
    ax.set(title="Delay absorption: P(LATE) by inbound delay x scheduled turnaround",
           xlabel="Inbound leg departure delay observed by T (min)", ylabel="Scheduled turnaround (min)")
    save(fig, "p09_propagation_absorption")
    big = d[d["prev_dep_delay_est"] >= 15]
    covered = big["sched_turn_min"] - 30 >= big["prev_dep_delay_est"]     # buffer beyond a 30-min minimum turn
    ratio = big.loc[covered, "LATE"].mean() / big.loc[~covered, "LATE"].mean()
    return {"absorption_ratio": float(ratio), "p_late_covered": float(big.loc[covered, "LATE"].mean()),
            "p_late_not_covered": float(big.loc[~covered, "LATE"].mean()), "n": int(len(big))}
