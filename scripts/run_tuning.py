"""Stage 6a: hyper-parameter search on the *tuning* folds only.

Tuning folds (validation June and July 2025) are disjoint in time from the benchmark
evaluation folds (validation Aug-Nov), so the benchmark numbers are not biased by the
selection. Selection criterion: mean PR-AUC (Average Precision) over the tuning folds,
ties broken by ROC-AUC. Random search over discrete grids (defaults always included).

Usage::

    python -m scripts.run_tuning                    # all models
    python -m scripts.run_tuning --models xgboost lightgbm
"""
from __future__ import annotations

import argparse
import json
import random

import pandas as pd

from src.features.engineering import model_columns
from src.models.evaluation import load_dev_frame, run_trials
from src.models.registry import MODELS
from src.models.splits import make_folds
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger("tuning")

N_TRIALS = {"decision_tree": 30, "random_forest": 12, "adaboost": 10, "gradient_boosting": 10,
            "xgboost": 16, "lightgbm": 16, "catboost": 10}


def sample_configs(space: dict, defaults: dict, n: int, seed: int) -> list[dict]:
    """Defaults + up to n-1 distinct random configurations from a discrete space."""
    rng = random.Random(seed)
    configs, seen = [dict(defaults)], {json.dumps(defaults, sort_keys=True, default=str)}
    attempts = 0
    while len(configs) < n and attempts < 5000:
        attempts += 1
        c = dict(defaults)
        c.update({k: rng.choice(v) for k, v in space.items()})
        key = json.dumps(c, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            configs.append(c)
    return configs


def best_of(runs: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    agg = (runs.groupby(["trial", "params"])[["pr_auc", "roc_auc", "fit_seconds"]].mean()
           .reset_index().sort_values(["pr_auc", "roc_auc"], ascending=False))
    return json.loads(agg.iloc[0]["params"]), agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    X = load_dev_frame("T2h")
    cols = model_columns(X)
    folds = make_folds("tuning")
    cap = cfg["benchmark"]["tuning_train_cap"]
    out_dir = project_path("experiments")
    best_path = out_dir / "best_params.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else {}
    keys = args.models or [k for k in MODELS if k != "majority"]
    all_runs = []
    for key in keys:
        spec = MODELS[key]
        if key == "logreg":
            trials = [{"C": c, "class_weight": w} for c in spec.space["C"] for w in spec.space["class_weight"]]
        elif key == "pca_logreg":
            lr = best.get("logreg", MODELS["logreg"].defaults)
            trials = [{**lr, "n_components": k} for k in spec.space["n_components"]]
        else:
            trials = sample_configs(spec.space, spec.defaults, N_TRIALS[key], seed)
        log.info("tuning %s: %d trials x %d folds (cap=%d)", key, len(trials), len(folds), cap)
        runs = run_trials(spec, trials, X, cols, folds, seeds=[0], cap=cap, stage="tuning", model_key=key)
        params, agg = best_of(runs)
        best[key] = params
        agg.insert(0, "model", key)
        agg.to_csv(out_dir / f"tuning_{key}.csv", index=False)
        all_runs.append(runs)
        best_path.write_text(json.dumps(best, indent=2, default=str))
        log.info("best %s: PR-AUC=%.4f ROC-AUC=%.4f params=%s", key, agg.iloc[0]["pr_auc"], agg.iloc[0]["roc_auc"],
                 params)
    best["majority"] = {}
    best_path.write_text(json.dumps(best, indent=2, default=str))


if __name__ == "__main__":
    main()
