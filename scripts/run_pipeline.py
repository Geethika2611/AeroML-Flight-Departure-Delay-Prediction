"""End-to-end reproduction of the project, stage by stage.

    python -m scripts.run_pipeline --fresh          # INDEPENDENT REPRODUCTION from an empty state (recommended)
    python -m scripts.run_pipeline --from tuning    # resume at a stage (keeps existing outputs)

The repository ships the original results so that they can be read without recomputation. ``--fresh``
first deletes every generated artefact (``scripts/clean_outputs.py``: tables, figures, report, notebooks,
processed data and the final-test lock), then runs every stage, and finally compares the recomputed
numbers with the committed reference results (``scripts/compare_with_reference.py``).

Stages (in order):
  download   -> BTS monthly files (2025 + Jan-Sep 2026) + IEM METAR for the 40 busiest airports
  build      -> cleaning, weather parsing, checkpoint feature frames (T-24h .. T-30m)
  eda        -> exploratory figures (development year 2025 only)
  tests      -> pytest suite (target, splits, leakage, features)
  tuning     -> random search on tuning folds (Jun, Jul 2025)
  benchmark  -> all models on evaluation folds (Aug-Nov 2025) x 3 seeds; pre-registers final model
  extra      -> extra analyses (validation data only); writes the threshold choice
  final      -> the single test-period evaluation (Jan-Sep 2026)
  report     -> test analysis + PDF/Markdown report
  notebooks  -> re-executes notebooks/01..06
  compare    -> recomputed vs. committed reference results (freshness + agreement)
"""
from __future__ import annotations

import argparse
import subprocess
import sys

WEATHER_AIRPORTS = ("ORD DEN DFW ATL CLT PHX LAX LAS SEA MCO SFO BOS DCA LGA DTW EWR IAH SLC MSP MIA BNA JFK PHL SAN "
                    "BWI AUS FLL TPA MDW DAL STL PDX HNL SMF IAD HOU RDU MSY MCI IND").split()

STAGES = {
    "download": [["-m", "src.data.download", "bts"], ["-m", "src.data.download", "weather", "--airports", *WEATHER_AIRPORTS]],
    "build": [["-m", "scripts.build_dataset"]],
    "eda": [["-m", "src.analysis.eda"]],
    "tests": [["-m", "pytest", "-q", "tests"]],
    "tuning": [["-m", "scripts.run_tuning"]],
    "benchmark": [["-m", "scripts.run_benchmarks"]],
    "extra": [["-m", "scripts.run_extra_analysis"]],
    "final": [["-m", "scripts.run_final_test"]],
    "report": [["-m", "scripts.generate_report"]],
    "notebooks": [["-m", "scripts.make_notebooks"]],
    "compare": [["-m", "scripts.compare_with_reference"]],
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true", help="delete all generated outputs first (independent reproduction)")
    ap.add_argument("--from", dest="start", choices=list(STAGES), default="download")
    ap.add_argument("--to", dest="end", choices=list(STAGES), default="compare")
    args = ap.parse_args()
    if args.fresh:
        if args.start != "download":
            ap.error("--fresh always starts at the download stage")
        print("=== fresh reproduction: removing all generated outputs", flush=True)
        subprocess.run([sys.executable, "-m", "scripts.clean_outputs", "--yes"], check=True)
    names = list(STAGES)
    for name in names[names.index(args.start): names.index(args.end) + 1]:
        for cmd in STAGES[name]:
            print(f"\n=== stage {name}: python {' '.join(cmd[:4])} ...", flush=True)
            # 'compare' reports differences through its exit code; show them instead of aborting
            subprocess.run([sys.executable, *cmd], check=(name != "compare"))


if __name__ == "__main__":
    main()
