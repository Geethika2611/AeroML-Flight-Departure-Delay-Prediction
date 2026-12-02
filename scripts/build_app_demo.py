"""Build the small data bundle that lets the Streamlit app run without the full pipeline outputs.

The app (``app/app.py``) normally reads the trained model, the 370 MB feature table and the stored
test predictions written by the pipeline. None of these are committed. This script copies the
final model and the last 28 days of feature rows into ``app/demo/`` (about 20 MB in total). The
rows carry the final model's stored test-set probability in a ``p`` column. A fresh clone or a
hosted copy of the app can then run straight away.

Usage (after ``scripts/run_final_test.py`` has run)::

    python -m scripts.build_app_demo
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import predictor as P  # noqa: E402


def main() -> None:
    missing = [p for p in P.FULL_FILES if not p.exists()]
    if missing:
        raise SystemExit("Run the pipeline first; missing: " + ", ".join(str(m.relative_to(ROOT)) for m in missing))
    P.DEMO_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(P.MODEL_PATH, P.DEMO_MODEL)

    last = pd.read_parquet(P.FEATURES_PATH, columns=["sched_date"])["sched_date"].max()
    start = last - pd.Timedelta(days=P.REF_DAYS - 1)
    recent = pd.read_parquet(P.FEATURES_PATH, filters=[("sched_date", ">=", start)])
    pred = pd.read_parquet(P.TEST_PRED_PATH)
    recent = recent.merge(pred, on="fid", how="left")
    recent.to_parquet(P.DEMO_FLIGHTS, compression="zstd", index=False)

    n_pred = int(recent["p"].notna().sum())
    size = sum(f.stat().st_size for f in (P.DEMO_MODEL, P.DEMO_FLIGHTS)) / 1e6
    print(f"wrote {P.DEMO_DIR.relative_to(ROOT)}: {len(recent):,} flights "
          f"({start:%d %b} - {last:%d %b %Y}), {n_pred:,} with stored test predictions, {size:.1f} MB")


if __name__ == "__main__":
    main()
