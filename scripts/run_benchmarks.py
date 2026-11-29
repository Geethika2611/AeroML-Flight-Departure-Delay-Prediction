"""Stage 6b: benchmark every model with its tuned configuration on the evaluation folds.

Protocol: 4 forward-chaining folds (validation Aug, Sep, Oct, Nov 2025) x 3 seeds,
identical training-row cap for all models. Outputs:

* ``outputs/tables/benchmark_runs.csv``     - one row per (model, fold, seed)
* ``outputs/tables/benchmark_summary.csv``  - mean and std per model
* ``outputs/tables/benchmark_table.md``     - formatted results table
* ``outputs/experiments/predictions/eval_<model>.parquet`` - seed-0 validation predictions
* ``outputs/experiments/selected_model.json`` - the pre-registered final choice
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from src.features.engineering import model_columns
from src.models.evaluation import load_dev_frame, run_protocol, summarise
from src.models.registry import MODELS
from src.models.splits import make_folds
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger("benchmark")


def fmt(mean: float, std: float, d: int = 4) -> str:
    return f"{mean:.{d}f} ± {std:.{d}f}"


def write_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        rows.append({
            "Model": r["model_name"],
            "ROC-AUC": fmt(r["roc_auc_mean"], r["roc_auc_std"]),
            "PR-AUC (AP)": fmt(r["pr_auc_mean"], r["pr_auc_std"]),
            "AP lift": f"{r['ap_lift_mean']:.2f}",
            "Brier": fmt(r["brier_mean"], r["brier_std"]),
            "Log loss": f"{r['log_loss_mean']:.4f}",
            "Accuracy@0.5": f"{r['accuracy_mean']:.4f}",
            "Precision@0.5": f"{r['precision_mean']:.3f}",
            "Recall@0.5": f"{r['recall_mean']:.3f}",
            "F1@0.5": f"{r['f1_mean']:.3f}",
            "Bal.Acc@0.5": f"{r['balanced_accuracy_mean']:.3f}",
            "F1@budget": f"{r['f1_at_budget_mean']:.3f}",
            "Fit s": f"{r['fit_seconds_mean']:.1f}",
            "Predict s": f"{r['predict_seconds_mean']:.1f}",
            "Runs": int(r["n_runs"]),
        })
    t = pd.DataFrame(rows)
    (project_path("tables") / "benchmark_table.md").write_text(t.to_markdown(index=False), encoding="utf-8")
    return t


def paired_comparison(runs: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Paired (same fold, same seed) PR-AUC/ROC-AUC differences of ``ref`` against every other model.

    Pairing removes the month-to-month variance shared by all models, which dominates the
    unpaired standard deviation."""
    p = runs.pivot_table(index=["fold", "seed"], columns="model", values="pr_auc")
    q = runs.pivot_table(index=["fold", "seed"], columns="model", values="roc_auc")
    rows = []
    for m in p.columns:
        if m == ref:
            continue
        d, e = p[ref] - p[m], q[ref] - q[m]
        rows.append({"model": m, "d_pr_auc_mean": d.mean(), "d_pr_auc_sd": d.std(), "pr_wins": int((d > 0).sum()),
                     "d_roc_auc_mean": e.mean(), "roc_wins": int((e > 0).sum()), "n_pairs": len(d)})
    return pd.DataFrame(rows)


def select_model(summary: pd.DataFrame, runs: pd.DataFrame) -> dict:
    """Selection rule (v2): highest mean validation PR-AUC, confirmed by paired fold/seed comparison.

    v1 broke ties among models within one *unpaired* sd by the lowest sd. That sd is dominated by
    month-to-month variation shared by all models, so differences in it are noise; v1 is kept in
    ``selected_model_v1_superseded.json`` and the revision is documented in the report. Both rules
    use validation data only - the test month had not been loaded when either was applied.
    """
    s = summary[summary["model"] != "majority"].sort_values("pr_auc_mean", ascending=False)
    chosen = s.iloc[0]
    pc = paired_comparison(runs[runs["model"] != "majority"], chosen["model"])
    pc.to_csv(project_path("tables") / "paired_comparison.csv", index=False)
    best_params = json.loads((project_path("experiments") / "best_params.json").read_text())
    sel = {"model": chosen["model"], "model_name": chosen["model_name"], "params": best_params[chosen["model"]],
           "validation_pr_auc": float(chosen["pr_auc_mean"]), "validation_roc_auc": float(chosen["roc_auc_mean"]),
           "paired_pr_wins": {r["model"]: f"{r['pr_wins']}/{r['n_pairs']}" for _, r in pc.iterrows()},
           "rule": "v2: max mean validation PR-AUC over 12 fold-seed runs, confirmed by paired comparison",
           "selected_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    sel["sha256"] = hashlib.sha256(json.dumps(sel, sort_keys=True, default=str).encode()).hexdigest()
    return sel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--select-only", action="store_true", help="re-apply the selection rule to saved runs")
    args = ap.parse_args()
    cfg = load_config()
    if args.select_only:
        runs = pd.read_csv(project_path("tables") / "benchmark_runs.csv")
        sel = select_model(pd.read_csv(project_path("tables") / "benchmark_summary.csv"), runs)
        (project_path("experiments") / "selected_model.json").write_text(json.dumps(sel, indent=2, default=str))
        log.info("pre-registered final model: %s", sel["model_name"])
        return
    X = load_dev_frame("T2h")
    cols = model_columns(X)
    folds = make_folds("eval")
    best = json.loads((project_path("experiments") / "best_params.json").read_text())
    runs_path = project_path("tables") / "benchmark_runs.csv"
    prev = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame()
    keys = args.models or list(MODELS)
    new = []
    for key in keys:
        spec = MODELS[key]
        params = best.get(key, spec.defaults)
        log.info("benchmark %s with %s", key, params)
        new.append(run_protocol(spec, params, X, cols, folds, seeds=cfg["benchmark"]["seeds"],
                                cap=cfg["benchmark"]["train_cap"], stage="eval", model_key=key, save_predictions=True))
    runs = pd.concat([prev[~prev["model"].isin(keys)] if len(prev) else prev, *new], ignore_index=True)
    order = {k: i for i, k in enumerate(MODELS)}
    runs = runs.sort_values(["model", "fold", "seed"], key=lambda s: s.map(order) if s.name == "model" else s)
    runs.to_csv(runs_path, index=False)
    summary = summarise(runs)
    summary.to_csv(project_path("tables") / "benchmark_summary.csv", index=False)
    print(write_table(summary).to_string(index=False))
    if set(MODELS) <= set(runs["model"]):
        sel = select_model(summary, runs)
        path = project_path("experiments") / "selected_model.json"
        path.write_text(json.dumps(sel, indent=2, default=str))
        log.info("pre-registered final model: %s", sel["model_name"])


if __name__ == "__main__":
    main()
