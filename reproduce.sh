#!/usr/bin/env bash
# One-command reproduction for macOS / Linux.
#
#   bash reproduce.sh               # full run (many hours)
#   bash reproduce.sh --check-only  # setup + quick checks only (~10 min)
#
# Creates .venv, installs requirements.txt, keeps the machine awake (macOS: caffeinate), deletes all
# committed results, recomputes everything and compares with the original results. Log: run_log.txt
set -euo pipefail
cd "$(dirname "$0")"

PY=$(command -v python3.13 || command -v python3.12 || command -v python3 || true)
[ -n "$PY" ] || { echo "Python 3.12+ not found"; exit 1; }
"$PY" -c 'import sys; assert sys.version_info >= (3, 12), "Python 3.12+ required"'
echo "Using $("$PY" --version)"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/python -m pip install -r requirements.txt --quiet
.venv/bin/python -c "import pandas, sklearn, xgboost, lightgbm, catboost, shap; print('all packages OK')"

echo; echo "Quick checks:"
.venv/bin/python -m scripts.run_final_test || true          # expected: refuses (test period already used once)
.venv/bin/python -m scripts.clean_outputs --dry-run | tail -1
if [ "${1:-}" = "--check-only" ]; then echo "Setup OK. Run without --check-only for the full reproduction."; exit 0; fi

AWAKE=""; command -v caffeinate >/dev/null && AWAKE="caffeinate -i"
echo; echo "Starting full reproduction at $(date). This takes many hours; keep the machine plugged in."
$AWAKE .venv/bin/python -m scripts.run_pipeline --fresh 2>&1 | tee run_log.txt
echo; echo "Finished. Comparison: outputs/tables/reproduction_check.csv   Log: run_log.txt"
