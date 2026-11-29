"""Compare a reproduction's results with the committed reference results.

The reference is read directly from git (default: the ``HEAD`` commit), so this works in any clone.
Two things are checked:

1. **Freshness** - every compared result file must have been written *after* the reproduction started
   (marker written by ``scripts/clean_outputs.py --yes``). This proves the numbers were recomputed
   and are not the committed copies.
2. **Agreement** - counts must match exactly. Metrics must agree within a tolerance; multi-threaded
   tree learners are not bit-for-bit deterministic across machines and library builds. Raw data files
   are also compared by SHA-256 with the reference download manifest, because BTS can revise
   published months.

Usage::

    python -m scripts.compare_with_reference            # reference = HEAD
    python -m scripts.compare_with_reference --ref v1   # any git commit / tag
Exit code 0 = everything fresh and within tolerance, 1 otherwise.
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.utils.config import PROJECT_ROOT

MARKER = PROJECT_ROOT / "outputs" / "reproduction_started.txt"
TOL_METRIC = 0.002      # ROC-AUC / PR-AUC tolerance for benchmark and test metrics
TOL_ANALYSIS = 0.004    # extra analyses (smaller samples, more variance)


def ref_bytes(ref: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{ref}:{path}"], cwd=PROJECT_ROOT, capture_output=True, check=True).stdout


def ref_csv(ref, path):
    return pd.read_csv(io.BytesIO(ref_bytes(ref, path)))


def ref_json(ref, path):
    return json.loads(ref_bytes(ref, path))


class Report:
    def __init__(self):
        self.rows = []

    def add(self, check, item, reference, reproduced, ok, note=""):
        self.rows.append({"check": check, "item": item, "reference": reference, "reproduced": reproduced,
                          "status": "OK" if ok else "DIFF", "note": note})


def compare_metrics(R, ref, path, key, cols, tol, label):
    a = ref_csv(ref, path).set_index(key)
    b = pd.read_csv(PROJECT_ROOT / path).set_index(key)
    for k in a.index:
        for c in cols:
            if k not in b.index:
                R.add(label, f"{k} {c}", round(a.loc[k, c], 4), "missing", False)
                continue
            x, y = float(a.loc[k, c]), float(b.loc[k, c])
            R.add(label, f"{k} {c}", round(x, 4), round(y, 4), abs(x - y) <= tol, f"|diff| {abs(x - y):.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD", help="git commit holding the reference results")
    args = ap.parse_args()
    ref = args.ref
    R = Report()

    # ---------------- 1. freshness
    files = ["outputs/tables/cleaning_log.csv", "outputs/tables/hub_airports.csv",
             "outputs/tables/benchmark_summary.csv", "outputs/tables/test_summary.csv",
             "outputs/tables/test_final_model.json", "outputs/tables/horizon_summary.csv",
             "outputs/tables/ablation_summary.csv", "outputs/experiments/selected_model.json",
             "reports/final_report.pdf"]
    if not MARKER.exists():
        R.add("freshness", "reproduction marker", "-", "missing", False,
              "run `python -m scripts.run_pipeline --fresh` (or clean_outputs --yes) first")
        start = None
    else:
        start = datetime.fromisoformat(MARKER.read_text().strip())
        R.add("freshness", "reproduction started", "-", start.isoformat(timespec="seconds"), True)
    for f in files:
        p = PROJECT_ROOT / f
        if not p.exists():
            R.add("freshness", f, "-", "missing", False, "stage did not run")
            continue
        written = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        fresh = start is not None and written > start
        R.add("freshness", f, "-", written.isoformat(timespec="seconds"), fresh,
              "recomputed" if fresh else "NOT recomputed (older than reproduction start)")

    # ---------------- 2. raw data identical to the reference downloads?
    try:
        m_ref = ref_json(ref, "data/raw/meta/download_manifest.json")
        m_new = json.loads((PROJECT_ROOT / "data/raw/meta/download_manifest.json").read_text())
        same = sum(m_new.get(k, {}).get("sha256") == v["sha256"] for k, v in m_ref.items())
        R.add("raw data", "files with identical SHA-256", len(m_ref), same, same == len(m_ref),
              "different hashes = source data revised since the reference download")
    except Exception as exc:  # noqa: BLE001
        R.add("raw data", "manifest", "-", "unavailable", False, str(exc)[:80])

    # ---------------- 3. data preparation: exact
    try:
        a = ref_csv(ref, "outputs/tables/cleaning_log.csv").set_index("step")["rows_affected"]
        b = pd.read_csv(PROJECT_ROOT / "outputs/tables/cleaning_log.csv").set_index("step")["rows_affected"]
        for step in a.index:
            R.add("cleaning (exact)", step, int(a[step]), int(b.get(step, -1)), int(a[step]) == int(b.get(step, -1)))
        ha = ref_csv(ref, "outputs/tables/hub_airports.csv").iloc[:, 0].tolist()
        hb = pd.read_csv(PROJECT_ROOT / "outputs/tables/hub_airports.csv").iloc[:, 0].tolist()
        R.add("cleaning (exact)", "hub airports", " ".join(sorted(ha)), " ".join(sorted(hb)), sorted(ha) == sorted(hb))
    except Exception as exc:  # noqa: BLE001
        R.add("cleaning (exact)", "tables", "-", "unavailable", False, str(exc)[:80])

    # ---------------- 3b. tuned hyper-parameters (a different choice explains metric differences of that model)
    try:
        pa = ref_json(ref, "outputs/experiments/best_params.json")
        pb = json.loads((PROJECT_ROOT / "outputs/experiments/best_params.json").read_text())
        for k in pa:
            same = json.dumps(pa[k], sort_keys=True) == json.dumps(pb.get(k), sort_keys=True)
            R.add("tuning", f"{k} chosen hyper-parameters", "reference", "same" if same else "different", same,
                  "" if same else "near-tie on tuning folds resolved differently; explains small metric DIFFs of this model")
    except Exception as exc:  # noqa: BLE001
        R.add("tuning", "best_params.json", "-", "unavailable", False, str(exc)[:80])

    # ---------------- 4. model results: tolerance
    for path, key, cols, tol, label in [
        ("outputs/tables/benchmark_summary.csv", "model", ["roc_auc_mean", "pr_auc_mean"], TOL_METRIC, "validation"),
        ("outputs/tables/test_summary.csv", "model", ["roc_auc_mean", "pr_auc_mean"], TOL_METRIC, "test (all models)"),
        ("outputs/tables/ablation_summary.csv", "variant", ["pr_auc_mean"], TOL_ANALYSIS, "ablation"),
    ]:
        try:
            compare_metrics(R, ref, path, key, cols, tol, label)
        except Exception as exc:  # noqa: BLE001
            R.add(label, path, "-", "unavailable", False, str(exc)[:80])
    try:
        a = ref_csv(ref, "outputs/tables/horizon_summary.csv")
        b = pd.read_csv(PROJECT_ROOT / "outputs/tables/horizon_summary.csv")
        m = a.merge(b, on=["feature_set", "hours_before"], suffixes=("_ref", "_new"))
        for _, r in m.iterrows():
            d = abs(r["pr_auc_mean_ref"] - r["pr_auc_mean_new"])
            R.add("horizon", f"{r['feature_set']} T-{r['hours_before']:g}h PR-AUC", round(r["pr_auc_mean_ref"], 4),
                  round(r["pr_auc_mean_new"], 4), d <= TOL_ANALYSIS, f"|diff| {d:.4f}")
    except Exception as exc:  # noqa: BLE001
        R.add("horizon", "summary", "-", "unavailable", False, str(exc)[:80])
    try:
        a = ref_json(ref, "outputs/tables/test_final_model.json")
        b = json.loads((PROJECT_ROOT / "outputs/tables/test_final_model.json").read_text())
        for k in ("n_test", "test_start", "test_end", "model"):
            R.add("final test", k, a[k], b[k], a[k] == b[k])
        for k in ("roc_auc", "pr_auc"):
            R.add("final test", k, round(a[k], 4), round(b[k], 4), abs(a[k] - b[k]) <= TOL_METRIC,
                  f"|diff| {abs(a[k] - b[k]):.4f}")
        sa = ref_json(ref, "outputs/experiments/selected_model.json")["model"]
        sb = json.loads((PROJECT_ROOT / "outputs/experiments/selected_model.json").read_text())["model"]
        R.add("final test", "selected model", sa, sb, sa == sb)
    except Exception as exc:  # noqa: BLE001
        R.add("final test", "results", "-", "unavailable", False, str(exc)[:80])

    df = pd.DataFrame(R.rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.max_rows", 500)
    print(df.to_string(index=False))
    out = PROJECT_ROOT / "outputs" / "tables" / "reproduction_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_bad = int((df["status"] == "DIFF").sum())
    print(f"\n{len(df) - n_bad} OK, {n_bad} DIFF  (reference = git {ref}; details saved to {out.relative_to(PROJECT_ROOT)})")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
