"""Model introspection: tree depth/pruning, PCA explained variance, SHAP, importance comparison.

Data used: development frame only. Explanations are computed for models trained on
fold F4's training window (2025-01-29..2025-10-30) and evaluated on F4's validation
month (November 2025) - never on test data.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.features.engineering import CATEGORICAL, feature_groups, model_columns
from src.models.evaluation import compute_metrics, fit_predict, load_dev_frame, make_pipeline, sample_rows
from src.models.registry import MODELS
from src.models.splits import make_folds
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger
from src.utils.plotting import INK2, PALETTE, plt, save

log = get_logger(__name__)
GROUP_LABEL = {"schedule": "Schedule & calendar", "static": "Static identity", "history": "Historical rates",
               "weather": "Weather", "realtime": "Real-time airport/network", "aircraft": "Aircraft rotation"}


def _best():
    return json.loads((project_path("experiments") / "best_params.json").read_text())


def _fold_data(X, fold_name: str, cap: int, seed: int = 0):
    fold = {f.name: f for f in make_folds("eval") + make_folds("tuning")}[fold_name]
    tr, va = fold.masks(X["sched_date"])
    tr_idx = sample_rows(np.where(tr)[0], cap, seed)
    return tr_idx, np.where(va)[0]


# --------------------------------------------------------------------------------------
def tree_depth_pruning() -> dict:
    """Justify depth & pruning: train/validation AUC vs. max_depth and vs. ccp_alpha (tuning fold T2)."""
    from joblib import Parallel, delayed
    from sklearn.metrics import roc_auc_score, average_precision_score

    X = load_dev_frame("T2h")
    cols = model_columns(X)
    tr, va = _fold_data(X, "T2", load_config()["benchmark"]["tuning_train_cap"])
    y = X["LATE"].to_numpy()
    spec = MODELS["decision_tree"]
    best = _best()["decision_tree"]

    def run(params):
        pipe = make_pipeline(spec, params, cols, 0).fit(X.iloc[tr][cols], y[tr])
        ptr = pipe.predict_proba(X.iloc[tr][cols])[:, 1]
        pva = pipe.predict_proba(X.iloc[va][cols])[:, 1]
        return {**params, "train_auc": roc_auc_score(y[tr], ptr), "val_auc": roc_auc_score(y[va], pva),
                "val_ap": average_precision_score(y[va], pva), "leaves": pipe[-1].get_n_leaves()}

    depths = list(range(1, 21)) + [None]
    dp = [dict(best, max_depth=d) for d in depths]
    alphas = [0.0, 1e-6, 3e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 3e-3]
    ap = [dict(best, max_depth=None, min_samples_leaf=1, min_samples_split=2, ccp_alpha=a) for a in alphas]
    res = Parallel(n_jobs=14)(delayed(run)(p) for p in dp + ap)
    d1, d2 = pd.DataFrame(res[:len(dp)]), pd.DataFrame(res[len(dp):])
    d1.to_csv(project_path("tables") / "dt_depth_curve.csv", index=False)
    d2.to_csv(project_path("tables") / "dt_pruning_curve.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = [str(d) if d else "None" for d in depths]
    axes[0].plot(x, d1["train_auc"], marker="o", ms=3, color=PALETTE[1], label="training ROC-AUC")
    axes[0].plot(x, d1["val_auc"], marker="o", ms=3, color=PALETTE[0], label="validation ROC-AUC")
    axes[0].axvline(str(best["max_depth"]), color=INK2, ls="--", lw=1)
    axes[0].set(title=f"Pre-pruning: depth (min_samples_leaf={best['min_samples_leaf']})", xlabel="max_depth",
                ylabel="ROC-AUC")
    axes[0].tick_params(axis="x", labelsize=7.5)
    axes[0].legend()
    xa = [f"{a:g}" for a in alphas]
    axes[1].plot(xa, d2["train_auc"], marker="o", ms=3, color=PALETTE[1], label="training ROC-AUC")
    axes[1].plot(xa, d2["val_auc"], marker="o", ms=3, color=PALETTE[0], label="validation ROC-AUC")
    for xi, (v, n) in enumerate(zip(d2["val_auc"], d2["leaves"])):
        axes[1].text(xi, v - 0.025, f"{n}", ha="center", fontsize=7, color=INK2)
    axes[1].set(title="Post-pruning: cost-complexity alpha (fully grown tree)", xlabel="ccp_alpha (labels = #leaves)",
                ylabel="ROC-AUC")
    axes[1].tick_params(axis="x", labelsize=7.5, rotation=45)
    axes[1].legend()
    save(fig, "m01_decision_tree_depth_pruning")
    return {"best_depth_val_auc": float(d1["val_auc"].max()),
            "argmax_depth": str(d1.loc[d1["val_auc"].idxmax(), "max_depth"]),
            "best_alpha": float(d2.loc[d2["val_auc"].idxmax(), "ccp_alpha"]),
            "best_alpha_val_auc": float(d2["val_auc"].max())}


# --------------------------------------------------------------------------------------
def pca_explained_variance() -> dict:
    """Explained-variance analysis of the standardised design matrix (fold F4 training rows)."""
    from sklearn.decomposition import PCA

    from src.models.preprocessing import make_preprocessor

    X = load_dev_frame("T2h")
    cols = model_columns(X)
    tr, _ = _fold_data(X, "F4", load_config()["benchmark"]["train_cap"])
    pre = make_preprocessor("ohe_scaled", cols).fit(X.iloc[tr][cols])
    Z = pre.transform(X.iloc[tr][cols])
    names = pre.get_feature_names_out()
    pca = PCA(svd_solver="full").fit(Z)
    cum = np.cumsum(pca.explained_variance_ratio_)
    need = {f"{int(t * 100)}%": int(np.searchsorted(cum, t) + 1) for t in (0.5, 0.8, 0.9, 0.95, 0.99)}
    tun_pca = pd.read_csv(project_path("experiments") / "tuning_pca_logreg.csv")
    tun_lr = pd.read_csv(project_path("experiments") / "tuning_logreg.csv")
    tun_pca["k"] = tun_pca["params"].apply(lambda s: json.loads(s)["n_components"])
    tun_pca["k_eff"] = tun_pca["k"].apply(lambda k: k if k >= 1 else int(np.searchsorted(cum, k) + 1))
    tun_pca = tun_pca.sort_values("k_eff")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(np.arange(1, len(cum) + 1), cum, color=PALETTE[0])
    axes[0].bar(np.arange(1, len(cum) + 1), pca.explained_variance_ratio_, color=PALETTE[2], width=1.0,
                label="per component")
    for t, k in need.items():
        if t in ("80%", "90%", "95%", "99%"):
            axes[0].axhline(float(t[:-1]) / 100, color=GRID_COLOR, lw=0.8)
            axes[0].annotate(f"{t}: {k} PCs", (k, float(t[:-1]) / 100), xytext=(5, -11), textcoords="offset points",
                             fontsize=8, color=INK2)
    axes[0].set(title=f"PCA explained variance ({Z.shape[1]} standardised inputs)", xlabel="Number of components",
                ylabel="Cumulative explained variance")
    axes[0].legend(loc="center right")
    axes[1].plot(tun_pca["k_eff"], tun_pca["pr_auc"], marker="o", ms=4, color=PALETTE[0], label="PCA(k) + LogReg")
    lr_best = tun_lr.sort_values("pr_auc", ascending=False).iloc[0]
    axes[1].axhline(lr_best["pr_auc"], color=PALETTE[1], ls="--", label="LogReg without PCA")
    axes[1].set(title="Tuning folds: PR-AUC vs. number of components", xlabel="Components kept (k)",
                ylabel="PR-AUC (mean of T1, T2)")
    axes[1].legend(loc="lower right")
    save(fig, "m02_pca_explained_variance")
    load = pd.DataFrame(pca.components_[:3].T, index=names, columns=["PC1", "PC2", "PC3"])
    top = {pc: load[pc].abs().sort_values(ascending=False).head(6).index.tolist() for pc in load}
    out = {"n_inputs": int(Z.shape[1]), "components_needed": need, "top_loadings": top,
           "pc1_var": float(pca.explained_variance_ratio_[0])}
    (project_path("tables") / "pca_summary.json").write_text(json.dumps(out, indent=2))
    return out


GRID_COLOR = "#cfcdc6"


# --------------------------------------------------------------------------------------
def shap_and_importance() -> dict:
    """SHAP explanations (LightGBM) and cross-model importance comparison at group level."""
    import shap

    X = load_dev_frame("T2h")
    cols = model_columns(X)
    groups = feature_groups(cols)
    g_of = {c: g for g, cs in groups.items() for c in cs}
    best = _best()
    tr, va = _fold_data(X, "F4", load_config()["benchmark"]["train_cap"])
    y = X["LATE"].to_numpy()
    rng = np.random.default_rng(0)
    va_s = np.sort(rng.choice(va, 20000, replace=False))

    # ---- SHAP for LightGBM
    pipe = make_pipeline(MODELS["lightgbm"], best["lightgbm"], cols, 0).fit(X.iloc[tr][cols], y[tr])
    Xv = pipe[0].transform(X.iloc[va_s][cols])
    expl = shap.TreeExplainer(pipe[-1])
    sv = expl.shap_values(Xv)
    sv = sv[1] if isinstance(sv, list) else sv
    base = float(np.ravel(expl.expected_value)[-1])
    imp = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
    imp.to_csv(project_path("tables") / "shap_importance_lightgbm.csv")
    grp = imp.groupby(imp.index.map(g_of)).sum().sort_values()

    Xnum = Xv.copy()
    for c in CATEGORICAL:
        Xnum[c] = Xnum[c].cat.codes.replace(-1, np.nan)
    plt.figure()
    shap.summary_plot(sv, Xnum.astype(float), max_display=20, show=False, plot_size=(9, 7))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP summary - LightGBM, validation month Nov 2025 (20k flights)", fontweight="bold")
    save(fig, "m03_shap_summary")

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh([GROUP_LABEL[g] for g in grp.index], grp.values, color=PALETTE[0], height=0.6)
    for i, v in enumerate(grp.values):
        ax.text(v + 0.002, i, f"{v / grp.sum():.0%}", va="center", fontsize=8.5, color=INK2)
    ax.set(title="Total mean |SHAP| by information group (log-odds)", xlabel="Sum of mean |SHAP value|")
    save(fig, "m04_shap_groups")

    # dependence plots of four key mechanisms
    feats = ["inbound_slack_est", "prev_dep_delay_est", "origin_late_known_frac_120m", "dep_hour"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.3))
    for ax, f in zip(axes, feats):
        j = cols.index(f)
        x = Xnum[f].to_numpy(float)
        lim = np.nanpercentile(x, [1, 99])
        m = (x >= lim[0]) & (x <= lim[1])
        ax.scatter(x[m], sv[m, j], s=2, alpha=0.25, color=PALETTE[0], rasterized=True)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set(title=f, xlabel="feature value", ylabel="SHAP (log-odds)" if f == feats[0] else "")
    fig.suptitle("SHAP dependence: how the main signals move the predicted log-odds", fontweight="bold")
    fig.tight_layout()
    save(fig, "m05_shap_dependence")

    # individual explanations: a confident true positive and a missed delay (false negative)
    p = pipe.predict_proba(X.iloc[va_s][cols])[:, 1]
    yv = y[va_s]
    cases = {"true positive (p high, LATE)": int(np.argmax(np.where(yv == 1, p, -1))),
             "false negative (p low, LATE)": int(np.argmin(np.where(yv == 1, p, 2)))}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    case_info = {}
    for ax, (name, i) in zip(axes, cases.items()):
        contrib = pd.Series(sv[i], index=cols)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:10])[::-1]
        vals = Xv.iloc[i]
        labels = [f"{c} = {vals[c]:.0f}" if isinstance(vals[c], (int, float, np.floating)) and pd.notna(vals[c])
                  else f"{c} = {vals[c]}" for c in top.index]
        ax.barh(labels, top.values, color=[PALETTE[1] if v > 0 else PALETTE[0] for v in top.values], height=0.6)
        ax.axvline(0, color=INK2, lw=0.8)
        row = X.iloc[va_s[i]]
        ax.set_title(f"{name}\n{row['carrier']} {int(row['flight_num'])} {row['origin']}-{row['dest']} "
                     f"{row['sched_date'].date()} | p={p[i]:.2f}, actual delay {row['dep_delay']:.0f} min",
                     fontsize=9.5)
        ax.set_xlabel(f"SHAP contribution (log-odds; base value {base:.2f})")
        ax.tick_params(axis="y", labelsize=7.5)
        case_info[name] = {"p": float(p[i]), "delay": float(row["dep_delay"]), "top": top.round(3).to_dict()}
    fig.tight_layout()
    save(fig, "m06_shap_individual")

    # ---- importance comparison across models (group level, normalised)
    comp = {"LightGBM (SHAP)": grp / grp.sum()}
    for key in ["random_forest", "xgboost", "catboost", "decision_tree"]:
        pp = make_pipeline(MODELS[key], best[key], cols, 0).fit(X.iloc[tr][cols], y[tr])
        est = pp[-1]
        if key == "catboost":
            names, vals = cols, est.get_feature_importance()
        elif key == "xgboost":
            gain = est.get_booster().get_score(importance_type="total_gain")
            names, vals = list(gain.keys()), list(gain.values())
        else:
            names, vals = list(pp[0].get_feature_names_out()), est.feature_importances_
        s = pd.Series(vals, index=names, dtype=float)

        def base_name(n):
            if n in g_of:                       # a real feature (e.g. origin_late_frac_obs_60m), not a dummy
                return n
            for c in CATEGORICAL:
                if n.startswith(c + "_"):
                    return c
            if n.startswith("missingindicator_"):
                return n.replace("missingindicator_", "")
            return n

        s = s.groupby(s.index.map(base_name)).sum()
        s = s.groupby(s.index.map(lambda n: g_of.get(n, "?"))).sum()
        comp[MODELS[key].name + " (native)"] = s / s.sum()
    comp = pd.DataFrame(comp).fillna(0).loc[list(grp.index[::-1])]
    comp.to_csv(project_path("tables") / "importance_by_group_models.csv")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.8 / comp.shape[1]
    xg = np.arange(len(comp))
    for i, c in enumerate(comp.columns):
        ax.bar(xg + i * w - 0.4 + w / 2, comp[c], width=w * 0.92, color=PALETTE[i], label=c)
    ax.set_xticks(xg, [GROUP_LABEL[g].replace(" ", "\n", 1) for g in comp.index])
    ax.set(title="Share of importance by information group across models", ylabel="Normalised importance")
    ax.legend(fontsize=8)
    save(fig, "m07_importance_comparison")
    return {"shap_top15": imp.head(15).round(4).to_dict(), "shap_group_share": (grp / grp.sum()).round(4).to_dict(),
            "cases": case_info, "importance_by_group": comp.round(4).to_dict()}
