"""Stage 9: the single, final evaluation on the held-out test period (2025-12-02 .. 12-31).

Preconditions (enforced):
  * ``outputs/experiments/selected_model.json`` exists (model chosen on validation only);
  * the decision threshold was chosen on validation predictions (``threshold_selection.json``);
  * the lock file ``FINAL_TEST_DONE`` does not exist - the test set is used once.

What is run
-----------
1. Every benchmark model, same protocol as validation: training rows sampled (cap, 3 seeds)
   from the *whole development period* (2025-01-29 .. 2025-11-30); test metrics as mean ± std.
2. The pre-registered model refit on *all* development rows (no cap, seed 0) - the
   "production" model - with its test predictions saved for the test-period analyses.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.features.engineering import model_columns
from src.models.evaluation import compute_metrics, fit_predict, load_dev_frame, load_test_frame, sample_rows, summarise
from src.models.registry import MODELS
from src.utils.config import load_config, project_path
from src.utils.logging import get_logger

log = get_logger("final_test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-run (only to regenerate files after a crash)")
    args = ap.parse_args()
    exp = project_path("experiments")
    lock = exp / "FINAL_TEST_DONE"
    if lock.exists() and not args.force:
        raise SystemExit(f"final test already executed ({lock.read_text().strip()}); refusing to touch the test set again")
    sel = json.loads((exp / "selected_model.json").read_text())
    thr = json.loads((exp / "threshold_selection.json").read_text())
    cfg = load_config()
    dev = load_dev_frame("T2h")
    test = load_test_frame("T2h")
    cols = model_columns(dev)
    best = json.loads((exp / "best_params.json").read_text())
    log.info("test period %s .. %s, %d flights, LATE rate %.4f", test["sched_date"].min().date(),
             test["sched_date"].max().date(), len(test), test["LATE"].mean())
    y_dev, y_test = dev["LATE"].to_numpy(), test["LATE"].to_numpy()
    budget = float(y_dev.mean())
    import time

    from joblib import Parallel, delayed

    from src.models.evaluation import SINGLE_THREADED, make_pipeline

    def fit_only(spec, params, Xtr, ytr, seed):
        """Fit in a worker; only the (small) training sample crosses the process boundary."""
        import warnings

        warnings.filterwarnings("ignore")
        t0 = time.perf_counter()
        pipe = make_pipeline(spec, params, list(Xtr.columns), seed).fit(Xtr, ytr)
        return pipe, time.perf_counter() - t0

    all_idx = np.arange(len(dev))
    jobs = []
    for key, spec in MODELS.items():
        for seed in cfg["benchmark"]["seeds"]:
            tr = sample_rows(all_idx, cfg["benchmark"]["train_cap"], seed)
            jobs.append((key, seed, (spec, best.get(key, spec.defaults), dev.iloc[tr][cols], y_dev[tr], seed)))
    single = [j for j in jobs if j[0] in SINGLE_THREADED]
    multi = [j for j in jobs if j[0] not in SINGLE_THREADED]
    fitted = Parallel(n_jobs=min(9, len(single)), backend="loky")(delayed(fit_only)(*j[2]) for j in single)
    fitted += [fit_only(*j[2]) for j in multi]
    # the test frame is scored only here, in the main process
    rows = []
    Xtest = test[cols]
    for (key, seed, _), (pipe, fs) in zip(single + multi, fitted):
        t0 = time.perf_counter()
        p = pipe.predict_proba(Xtest)[:, 1]
        m = compute_metrics(y_test, p, budget_rate=budget)
        rows.append({"model": key, "model_name": MODELS[key].name, "seed": seed, "fit_seconds": fs,
                     "predict_seconds": time.perf_counter() - t0, **m})
        log.info("%-28s seed=%d TEST ROC-AUC=%.4f PR-AUC=%.4f", MODELS[key].name, seed, m["roc_auc"], m["pr_auc"])
    del fitted
    order = {k: i for i, k in enumerate(MODELS)}
    runs = pd.DataFrame(rows).sort_values(["model", "seed"], key=lambda s: s.map(order) if s.name == "model" else s)
    runs.to_csv(project_path("tables") / "test_runs.csv", index=False)
    summarise(runs).to_csv(project_path("tables") / "test_summary.csv", index=False)

    # production refit of the pre-registered model on all development data
    key = sel["model"]
    p, pipe, fs, ps = fit_predict(MODELS[key], sel["params"], dev[cols], y_dev, test[cols], 0)
    m = compute_metrics(y_test, p, budget_rate=budget, threshold=thr["threshold"])
    m.update({"model": key, "threshold": thr["threshold"], "threshold_rule": thr["rule"], "fit_seconds": fs,
              "n_train": len(dev), "test_start": str(test["sched_date"].min().date()),
              "test_end": str(test["sched_date"].max().date()), "n_test": len(test)})
    (project_path("tables") / "test_final_model.json").write_text(json.dumps(m, indent=2, default=str))
    pd.DataFrame({"fid": test["fid"], "p": p.astype("float32")}).to_parquet(exp / "predictions" / "test_final.parquet",
                                                                            index=False)
    import joblib

    joblib.dump(pipe, project_path("models") / f"final_{key}.joblib")
    lock.write_text(datetime.now(timezone.utc).isoformat(timespec="seconds"))
    log.info("FINAL %s: ROC-AUC=%.4f PR-AUC=%.4f (threshold %.3f: precision=%.3f recall=%.3f)", key, m["roc_auc"],
             m["pr_auc"], thr["threshold"], m["precision"], m["recall"])


if __name__ == "__main__":
    main()
