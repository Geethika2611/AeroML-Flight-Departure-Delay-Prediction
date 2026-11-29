"""Unified evaluation protocol shared by every model.

Protocol (identical for all models)
-----------------------------------
for each forward-chaining fold (train window -> 1 gap day -> validation month):
    for each seed:
        * draw ``cap`` training rows uniformly at random *from the fold's training
          window* (seeded; the validation month is never sampled),
        * fit ``Pipeline(preprocessor, model)`` on those rows only,
        * score every validation flight, compute metrics.
Results are reported as mean ± standard deviation over the folds x seeds runs.

Metrics
-------
* ROC-AUC.
* PR-AUC, computed as **Average Precision**
  ``AP = sum_n (R_n - R_{n-1}) P_n`` over score thresholds (step-wise, no
  interpolation; sklearn ``average_precision_score``). A random/constant scorer has
  AP equal to the positive rate, so we also report the *AP lift* = AP / prevalence.
* Brier score and log loss (probability quality).
* Threshold metrics at the default 0.5 threshold (accuracy, precision, recall, F1,
  balanced accuracy, confusion matrix) and at a *fixed alert budget*: flag the
  top-k% highest-risk flights, with k = the training-window LATE rate (a label-free
  rule that makes models with different calibration comparable).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from src.models.base import ModelSpec
from src.models.preprocessing import make_preprocessor
from src.models.splits import Fold, dev_test_masks
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger(__name__)


# ------------------------------------------------------------------------------------
# data access with test-set protection
# ------------------------------------------------------------------------------------
def load_dev_frame(tag: str = "T2h") -> pd.DataFrame:
    """Load a feature frame restricted to the development period (test rows removed)."""
    X = pd.read_parquet(project_path("processed") / f"features_{tag}.parquet")
    dev, _ = dev_test_masks(X["sched_date"])
    X = X.loc[dev].reset_index(drop=True)
    X = _downcast(X)
    assert X["sched_date"].max() <= pd.Timestamp(load_config()["split"]["dev_end"])
    return X


def _downcast(X: pd.DataFrame) -> pd.DataFrame:
    f64 = X.select_dtypes("float64").columns
    X[f64] = X[f64].astype("float32")
    return X


def run_protocol(spec: ModelSpec, params: dict, *args, **kwargs) -> pd.DataFrame:
    """Evaluate a single hyper-parameter set under the common protocol."""
    return run_trials(spec, [params], *args, **kwargs)


def load_test_frame(tag: str = "T2h") -> pd.DataFrame:
    """Load the final test period. Only ``scripts/run_final_test.py`` may call this."""
    import inspect

    caller = Path(inspect.stack()[1].filename).name
    allowed = {"run_final_test.py"}
    if caller not in allowed:
        raise PermissionError(f"test frame requested by {caller}; the test set is reserved for the final run")
    X = pd.read_parquet(project_path("processed") / f"features_{tag}.parquet")
    _, test = dev_test_masks(X["sched_date"])
    return _downcast(X.loc[test].reset_index(drop=True))


# ------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------
def compute_metrics(y: np.ndarray, p: np.ndarray, budget_rate: float | None = None,
                    threshold: float = 0.5) -> dict:
    """All evaluation metrics for one set of predictions."""
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    prev = y.mean()
    constant = np.ptp(p) < 1e-12
    m = {
        "n": len(y), "prevalence": prev,
        "roc_auc": 0.5 if constant else roc_auc_score(y, p),
        "pr_auc": prev if constant else average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
    }
    m["ap_lift"] = m["pr_auc"] / prev
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    m.update({"accuracy": accuracy_score(y, yhat), "precision": precision_score(y, yhat, zero_division=0),
              "recall": recall_score(y, yhat, zero_division=0), "f1": f1_score(y, yhat, zero_division=0),
              "balanced_accuracy": balanced_accuracy_score(y, yhat),
              "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    if budget_rate is not None:
        k = max(1, int(round(budget_rate * len(y))))
        order = np.argsort(-p, kind="stable")
        flag = np.zeros(len(y), dtype=int)
        if not constant:
            flag[order[:k]] = 1
        tp_b = int((flag & y).sum())
        m["precision_at_budget"] = tp_b / k if not constant else prev
        m["recall_at_budget"] = tp_b / max(1, y.sum()) if not constant else budget_rate
        pb, rb = m["precision_at_budget"], m["recall_at_budget"]
        m["f1_at_budget"] = 2 * pb * rb / (pb + rb) if pb + rb > 0 else 0.0
    return m


# ------------------------------------------------------------------------------------
# fitting
# ------------------------------------------------------------------------------------
def make_pipeline(spec: ModelSpec, params: dict, columns: list[str], seed: int) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(spec.preproc, columns)), ("model", spec.build(params, seed))])


def sample_rows(idx: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    """Uniform random subsample (without replacement) of training indices, kept in time order."""
    if cap is None or len(idx) <= cap:
        return idx
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, size=cap, replace=False))


def fit_predict(spec: ModelSpec, params: dict, Xtr: pd.DataFrame, ytr: np.ndarray, Xev: pd.DataFrame,
                seed: int) -> tuple[np.ndarray, Pipeline, float, float]:
    """Fit on training rows only and return P(LATE) on the evaluation rows."""
    pipe = make_pipeline(spec, params, list(Xtr.columns), seed)
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    p = pipe.predict_proba(Xev)[:, 1]
    pred_s = time.perf_counter() - t0
    return p, pipe, fit_s, pred_s


#: models whose estimators are single-threaded -> parallelise over (fold, seed) tasks instead
SINGLE_THREADED = {"majority", "decision_tree", "logreg", "pca_logreg", "adaboost", "gradient_boosting"}


def _task(spec: ModelSpec, params: dict, Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame,
          yva: np.ndarray, seed: int, budget: float) -> tuple[dict, np.ndarray]:
    import warnings

    warnings.filterwarnings("ignore")
    p, _, fit_s, pred_s = fit_predict(spec, params, Xtr, ytr, Xva, seed)
    m = compute_metrics(yva, p, budget_rate=budget)
    m.update({"fit_seconds": fit_s, "predict_seconds": pred_s})
    return m, p


def run_trials(spec: ModelSpec, trials: list[dict], frame: pd.DataFrame, columns: list[str], folds: list[Fold],
               seeds: list[int], cap: int | None, stage: str, model_key: str,
               save_predictions: bool = False, extra: dict | None = None, n_jobs: int | None = None) -> pd.DataFrame:
    """Run the common protocol for one or more hyper-parameter sets.

    Returns one row per (trial, fold, seed) and logs every run to the experiment tracker.
    """
    from joblib import Parallel, delayed

    y_all = frame["LATE"].to_numpy()
    tasks, meta = [], []
    for fold in folds:
        tr_mask, va_mask = fold.masks(frame["sched_date"])
        tr_idx_all, va_idx = np.where(tr_mask)[0], np.where(va_mask)[0]
        gap_ok = frame["sched_date"].iloc[tr_idx_all].max() < frame["sched_date"].iloc[va_idx].min() - pd.Timedelta(days=1)
        assert gap_ok, "fold violates the one-day gap"
        budget = float(y_all[tr_idx_all].mean())
        Xva = frame.iloc[va_idx][columns]
        for seed in seeds:
            tr_idx = sample_rows(tr_idx_all, cap, seed)
            Xtr = frame.iloc[tr_idx][columns]
            for trial_id, params in enumerate(trials):
                tasks.append(delayed(_task)(spec, params, Xtr, y_all[tr_idx], Xva, y_all[va_idx], seed, budget))
                meta.append((trial_id, params, fold.name, seed, len(tr_idx), va_idx))
    if n_jobs is None:
        n_jobs = min(len(tasks), 14) if model_key in SINGLE_THREADED else 1
    if n_jobs > 1:
        results = Parallel(n_jobs=n_jobs, backend="loky", max_nbytes="50M")(tasks)
    else:
        results = [fn(*a, **kw) for fn, a, kw in tasks]
    rows, preds = [], []
    for (trial_id, params, fold_name, seed, n_tr, va_idx), (m, p) in zip(meta, results):
        rows.append({"model": model_key, "model_name": spec.name, "stage": stage, "trial": trial_id,
                     "fold": fold_name, "seed": seed, "n_train": n_tr, "n_val": len(va_idx),
                     "params": json.dumps(params, default=str), **m, **(extra or {})})
        log.info("%-28s %-6s trial=%d fold=%s seed=%d  ROC-AUC=%.4f  PR-AUC=%.4f  fit=%.0fs", spec.name, stage,
                 trial_id, fold_name, seed, m["roc_auc"], m["pr_auc"], m["fit_seconds"])
        if save_predictions and seed == seeds[0] and trial_id == 0:
            preds.append(pd.DataFrame({"fid": frame["fid"].iloc[va_idx].to_numpy(), "fold": fold_name,
                                       "model": model_key, "p": p.astype("float32")}))
    out = pd.DataFrame(rows)
    track(out)
    if save_predictions and preds:
        d = project_path("experiments") / "predictions"
        d.mkdir(exist_ok=True)
        pd.concat(preds).to_parquet(d / f"{stage}_{model_key}.parquet", index=False)
    return out


def track(df: pd.DataFrame) -> None:
    """Append runs to the experiment tracking log (JSON lines)."""
    path = project_path("experiments") / "runs.jsonl"
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(path, "a", encoding="utf-8") as fh:
        for rec in df.to_dict(orient="records"):
            rec["logged_utc"] = stamp
            fh.write(json.dumps(rec, default=str) + "\n")


def summarise(runs: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Mean ± std over all (fold, seed) runs per model."""
    metrics = metrics or ["roc_auc", "pr_auc", "ap_lift", "brier", "log_loss", "accuracy", "precision", "recall",
                          "f1", "balanced_accuracy", "precision_at_budget", "recall_at_budget", "f1_at_budget",
                          "fit_seconds", "predict_seconds"]
    g = runs.groupby(["model", "model_name"], sort=False)
    out = g[metrics].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_runs"] = g.size()
    return out.reset_index()
