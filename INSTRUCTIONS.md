# Running the whole project from scratch: complete guide

This guide recomputes **every** result of the project on your own computer and checks it against the original
results. It covers:

* what is already in the folder and how to delete it (section 4),
* what the "lock" is, where it lives in the code, and how to remove it (section 5),
* the commands to run everything, either in **one command** or stage by stage (sections 6–7),
* what you should see at every stage (section 9),
* how to tally your results with the original ones (section 10).

Commands are for **Windows PowerShell** (in VS Code: *Terminal → New Terminal*). macOS/Linux versions are given
where they differ.

---

## 1. The big picture (read this first)

The project downloads U.S. flight records (2025 + January–September 2026) and weather reports. It builds features,
tunes and compares 10 models on **2025** data, picks the best one, and tests it **once** on **2026**. It then writes a
PDF report and notebooks.

**The GitHub repository already contains our original results** (tables, figures, report, notebooks). That is
deliberate: graders can read them without hours of computation. But it means that **right after cloning, you
already "see" results, and seeing them proves nothing.** To check the project properly you must:

1. **delete** all those results,
2. **recompute** everything from nothing,
3. **compare** your new results with the originals, which stay safe inside git.

The commands below do exactly that.

---

## 2. What you need

| | |
|---|---|
| **Time** | ≈ 6–7 h on a 16-core desktop; **≈ 10–15 h on a typical laptop**. Start in the evening and run it overnight. |
| **RAM** | **16 GB** recommended. 8 GB will very likely fail while building features. Close browsers and other heavy apps. |
| **Disk** | ≈ 8 GB free (0.7 GB downloads + ≈ 3 GB processed data + ≈ 1.5 GB Python packages + headroom). |
| **Internet** | Stable, for ≈ 0.7 GB of downloads in the first ≈ 15–30 min. |
| **Power** | Laptop **plugged in**. Make sure Windows Update will not restart it overnight. |
| **Python** | **3.13** (3.12 also works) from https://www.python.org/downloads/. On Windows, tick **"Add python.exe to PATH"** during installation. |
| **Git** | https://git-scm.com/downloads |
| **GitHub access** | None needed: the repository is public. |

---

## 3. Get the code

```powershell
cd $HOME\Desktop
git clone https://github.com/Geethika2611/AeroML-Flight-Departure-Delay-Prediction.git
cd AeroML-Flight-Departure-Delay-Prediction
git log --oneline -1
```

If git asks you to log in, a browser opens: log in with your GitHub account. **Write down the commit id** printed by
`git log` (e.g. `9316cf9 ...`).

If you cloned it earlier, update instead of cloning again:
```powershell
cd $HOME\Desktop\AeroML-Flight-Departure-Delay-Prediction
git restore .            # throw away any local changes
git pull
```

Then create the Python environment once (≈ 5–10 min):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # macOS/Linux:  source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import pandas, sklearn, xgboost, lightgbm, catboost, shap; print('all packages OK')"
```

* After activation your prompt starts with `(.venv)`. **Every command in this guide must run in an activated
  terminal.** If you open a new terminal, `cd` into the project folder and run the `Activate` line again.
* *"running scripts is disabled on this system"* → run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
  in that terminal, then activate again.
* macOS only: `brew install libomp` (needed by LightGBM).

(If you use the one-command script in section 6A, it does this environment setup for you.)

---

## 4. What is already in the folder, and how to delete it

### What came with the clone

| Folder / file | Content | Recomputed by |
|---|---|---|
| `outputs/tables/` | ≈ 36 result tables (benchmark, test results, ablation, horizon, ...) | `benchmark`, `extra`, `final`, `report` |
| `outputs/figures/` | ≈ 32 figures | `eda`, `extra`, `report` |
| `outputs/experiments/` | tuning results, chosen hyper-parameters, chosen model and threshold, run log, **the lock** | `tuning`, `benchmark`, `extra`, `final` |
| `reports/final_report.pdf` / `.md` | the report | `report` |
| `notebooks/*.ipynb` | 6 executed notebooks | `notebooks` |
| `data/raw/meta/download_manifest.json` | SHA-256 fingerprints of every downloaded file (used for the comparison) | updated by `download` |

**Not** in the clone (too large; recreated by the run): `data/raw/bts`, `data/raw/weather`, `data/processed`,
`outputs/models`, `outputs/experiments/predictions`.

Two files are **kept on purpose** because they document the history of the original run:
`outputs/experiments/selected_model_v1_superseded.json` and `outputs/logs/final_test_attempt1_crashed.log`.

### Command: see what would be deleted (deletes nothing)
```powershell
python -m scripts.clean_outputs --dry-run
```
Expected: a list of files and the last line `90 generated files would be removed. ...` (≈ 90 in a fresh clone).

### Command: delete all outputs
```powershell
python -m scripts.clean_outputs --yes
```
This deletes all generated results **including the lock**, and writes a time-stamp file
`outputs/reproduction_started.txt`. The comparison later uses that time stamp to prove that your results were
recomputed after this moment. Code, data downloads and documentation are never touched.

> You normally don't need to run this yourself: `--fresh` (section 6) runs it automatically as its first step.
> The original results are never lost: they stay in git (`git restore outputs reports notebooks` brings them back).

---

## 5. The lock

### What it is and why it exists

The final test on 2026 must be used **once only**. If someone could re-run it, look at the numbers and change the
model, the test would turn into tuning and its result would be optimistic. Two mechanisms prevent this:

| Mechanism | Where | What it does |
|---|---|---|
| **Lock file** `outputs/experiments/FINAL_TEST_DONE` | `scripts/run_final_test.py`, lines ≈ 38–40 (check) and ≈ 106 (written) | Written at the very end of a successful final test, containing the time stamp. If the file exists, the script stops immediately with *"final test already executed (...); refusing to touch the test set again"*. |
| **Test-data guard** | `src/models/evaluation.py`, function `load_test_frame` (≈ lines 70–85) | Only the script `run_final_test.py` may load the 2026 test data. Any other script gets a `PermissionError`. |

There is also a `--force` option in `run_final_test.py`. It is meant only to regenerate files after a crash. **Do not
use it.**

### Does the lock exist on your laptop?

**Yes.** The lock is a file inside the repository, so every clone contains it (being a collaborator changes nothing).
See it:
```powershell
Get-Content outputs\experiments\FINAL_TEST_DONE      # shows: 2026-11-27T04:38:41+00:00
python -m scripts.run_final_test                     # refuses to run - this is correct
```

### How to remove it

* **Automatically (recommended):** the `--fresh` run (section 6) deletes it as its first step, together with all
  other results.
* **Manually**, if ever needed:
  ```powershell
  Remove-Item outputs\experiments\FINAL_TEST_DONE
  ```
  (macOS/Linux: `rm outputs/experiments/FINAL_TEST_DONE`)

Removing it is legitimate for a **from-scratch reproduction**. Your run repeats the whole procedure in the right
order: tune on June/July 2025, benchmark on Aug–Nov 2025, choose the model and threshold, and only then run the test
on 2026, exactly once. When your run finishes, a **new** lock with your time stamp is written, so your test cannot
be repeated either.

---

## 6. Running everything: the commands

**Yes, it is fine to run the whole pipeline at once.** That is the recommended way. Choose **one** of these options.

### Option A: one command that does everything (easiest)

From the project folder, in a normal PowerShell window (no activation needed):

```powershell
# 1) setup + quick checks only (~10 min) - confirms your computer is ready
powershell -ExecutionPolicy Bypass -File reproduce.ps1 -CheckOnly

# 2) the full run: setup, delete outputs + lock, recompute everything, compare (10-15 h)
powershell -ExecutionPolicy Bypass -File reproduce.ps1
```
macOS/Linux: `bash reproduce.sh --check-only`, then `bash reproduce.sh`.

It creates `.venv`, installs the packages and keeps the computer **awake while the window is open** (no settings are
changed). It then runs the full fresh pipeline and saves everything printed to **`run_log.txt`**. Expected output of
step 1:

```
Using Python 3.13
Creating virtual environment .venv ...
Installing packages (first time: ~5-10 min) ...
all packages OK

Quick checks:
final test already executed (2026-11-27T04:38:41+00:00); refusing to touch the test set again
90 generated files would be removed. ...

Setup OK. Run without -CheckOnly for the full reproduction.
```

### Option B: one pipeline command (after the setup in section 3)

```powershell
.\.venv\Scripts\Activate.ps1
python -m scripts.run_pipeline --fresh 2>&1 | Tee-Object -FilePath run_log.txt
```
(macOS/Linux: `python -m scripts.run_pipeline --fresh 2>&1 | tee run_log.txt`)

Keep the laptop awake yourself: *Settings → System → Power → Screen and sleep → "Never"* while plugged in, or on
macOS prefix the command with `caffeinate -i`.

`--fresh` = delete all outputs and the lock, then run **all** stages in order: `download → build → eda → tests →
tuning → benchmark → extra → final → report → notebooks → compare`.

### Option C: stage by stage (more control; same result)

Run these one after another in an activated terminal. Each stage needs the previous ones.

```powershell
python -m scripts.clean_outputs --yes                          # 0. delete all outputs + lock (instant)
python -m scripts.run_pipeline --from download  --to download  # 1. download data           (~15-30 min)
python -m scripts.run_pipeline --from build     --to build     # 2. clean + build features   (~45-90 min)
python -m scripts.run_pipeline --from eda       --to eda       # 3. exploratory figures      (~5 min)
python -m scripts.run_pipeline --from tests     --to tests     # 4. automated tests          (~3-5 min)
python -m scripts.run_pipeline --from tuning    --to tuning    # 5. hyper-parameter tuning   (~1.5-3 h)
python -m scripts.run_pipeline --from benchmark --to benchmark # 6. benchmark all models     (~1-2 h)
python -m scripts.run_pipeline --from extra     --to extra     # 7. extra analyses           (~1.5-3 h)
python -m scripts.run_pipeline --from final     --to final     # 8. the single 2026 test     (~1-1.5 h)
python -m scripts.run_pipeline --from report    --to report    # 9. test analysis + PDF      (~15 min)
python -m scripts.run_pipeline --from notebooks --to notebooks # 10. execute notebooks       (~5 min)
python -m scripts.run_pipeline --from compare   --to compare   # 11. compare with originals  (~1 min)
```

A good middle way: run steps 0–4 first with
`python -m scripts.run_pipeline --fresh --to tests`. If the setup is broken, it fails after ≈ 1.5 h instead of after
10 h. Then run the rest with `python -m scripts.run_pipeline --from tuning`. **Never** use `--fresh` for the second
part: it would delete the first part.

---

## 7. If the run stops in the middle

Find the last line starting with `=== stage` in `run_log.txt`. Restart from that stage **without** `--fresh`:

```powershell
.\.venv\Scripts\Activate.ps1
python -m scripts.run_pipeline --from benchmark 2>&1 | Tee-Object -FilePath run_log_part2.txt
```
(Replace `benchmark` with the stage that failed: `download build eda tests tuning benchmark extra final report
notebooks compare`.)

* **Stopped during `final`?** Check whether `outputs\experiments\FINAL_TEST_DONE` exists. **No:** restart with
  `--from final`. **Yes:** the test has finished, so restart with `--from report`.
* **`Too many requests` / network error during `download`:** wait a few minutes, restart `--from download`.
  Files that are already downloaded are skipped.
* **`MemoryError`, or the laptop freezes during `build`:** close all other programs and restart `--from build`.
* **The laptop slept:** the run simply pauses and continues when it wakes. Nothing to do.

---

## 8. Do not do these

* Don't edit files in `src/`, `scripts/`, `config/` or `tests/` before or during the run.
* Don't commit or push anything to GitHub. The comparison needs the original results in git.
* Don't use `run_final_test --force`, and don't start a second run while one is still going.

---

## 9. What you should see at each stage (expected output)

Times are from our 16-core desktop; a laptop typically needs 1.5–2.5× longer. Lines below are the important ones
in the log; there is more output in between.

### Stage `download`
```
downloaded ontime_2025_01.zip (27.1 MB)            ... 21 files: 2025_01 ... 2025_12, 2026_01 ... 2026_09
downloaded asos_ORD_2025.csv (0.9 MB)              ... 80 files: 40 airports x 2 periods
```
Files: `data/raw/bts/*.zip` (21), `data/raw/weather/*.csv` (80).

### Stage `build`
The cleaning log lines appear once for 2025 and once for 2026. Final lines:
```
saved national table: 12300617 rows
weather table: 716498 observations, 40 stations
hub airports: ['ORD', 'DEN', 'DFW', 'ATL', 'PHX', 'CLT', 'LAX', 'LAS', 'SEA', 'MCO']
chunk 2025-01-29..2025-12-31: 2173909 target flights, ...
checkpoint T24h: 3922722 rows, 95 features ({'schedule': 15, 'static': 3, 'aircraft': 12, 'realtime': 13, 'history': 20, 'weather': 32})
checkpoint T6h: 3922722 rows, 95 features (...)
checkpoint T2h: 3922722 rows, 95 features (...)
checkpoint T1h: 3922722 rows, 95 features (...)
checkpoint T0p5h: 3922722 rows, 95 features (...)
```
Files: `data/processed/flights_national.parquet`, `weather.parquet`, `airports.csv`, `features_T*.parquet` (5),
and `outputs/tables/cleaning_log.csv`, `hub_airports.csv`.

### Stage `eda`
`EDA done`. Files: `outputs/figures/eda_01 ... eda_09`, `x00_split_timeline.png`, `outputs/tables/eda_summary.json`.

### Stage `tests`
```
28 passed
```
Any `failed` or `skipped` is a problem; see section 11.

### Stage `tuning`
One summary line per model, for example:
```
best decision_tree: PR-AUC=0.7441 ROC-AUC=0.8213 params={'max_depth': 8, 'min_samples_leaf': 100, ...}
best lightgbm: PR-AUC=0.7879 ROC-AUC=0.8502 params={'n_estimators': 800, 'learning_rate': 0.02, 'num_leaves': 31, ...}
```
Your tuning PR-AUC values can differ in the 3rd decimal from these (see the note in section 10.4). Files:
`outputs/experiments/tuning_*.csv` (9), `best_params.json`.

### Stage `benchmark`
120 lines like `LightGBM  eval  trial=0 fold=F1 seed=0  ROC-AUC=0.84..  PR-AUC=0.75..` (10 models × 4 folds × 3
seeds). Then a results table and finally
```
pre-registered final model: LightGBM
```
Files: `outputs/tables/benchmark_summary.csv`, `benchmark_runs.csv`, `benchmark_table.md`, `paired_comparison.csv`,
`outputs/experiments/selected_model.json`.

### Stage `extra`
Lines `finished curves`, `thresholds`, `novel_metrics`, `errors`, `congestion_weather`, `propagation`, `stability`,
`tree`, `pca`, `shap`, `imbalance`, `learning_curve`, `ablation`, `horizon`. Files: many figures (`p01…p09`,
`m01…m07`, `x01…x03`), tables, and `outputs/experiments/threshold_selection.json` (threshold ≈ **0.31**).

### Stage `final` (the one-time 2026 test)
```
test period 2026-01-02 .. 2026-09-30, 1748813 flights, LATE rate 0.2565
Majority baseline   seed=0 TEST ROC-AUC=0.5000 PR-AUC=0.2565
...                 (30 lines: 10 models x 3 seeds)
FINAL lightgbm: ROC-AUC=0.8519 PR-AUC=0.7562 (threshold 0.310: precision=0.653 recall=0.671)
```
Files: `outputs/tables/test_summary.csv`, `test_runs.csv`, `test_final_model.json`, and the **new lock**
`outputs/experiments/FINAL_TEST_DONE` with today's time stamp.

### Stage `report`
`report written: ...\reports\final_report.pdf`. The bootstrap step takes ≈ 10 min. The PDF has ≈ 45 pages, and its
title page shows **today's date**.

### Stage `notebooks`
`executed 01_data_understanding.ipynb` ... `executed 06_extra_analysis.ipynb`.

### Stage `compare`: the final verdict
A table of ≈ 114 checks, ending with a line like
```
114 OK, 0 DIFF  (reference = git HEAD; details saved to outputs\tables\reproduction_check.csv)
```

---

## 10. How to tally your results with the original ones

### 10.1 Automatic comparison (does all the work)

The last stage runs `python -m scripts.compare_with_reference`. You can also run it again at any time. It reads the
**original** results directly from git and compares them with **your** recomputed files. Open
`outputs\tables\reproduction_check.csv` in Excel to see every check. Columns: `check`, `item`, `reference` (ours),
`reproduced` (yours), `status` (OK / DIFF), `note`.

| Section (`check` column) | What it proves | Expected |
|---|---|---|
| `freshness` | every result file was written **after** your run started, i.e. truly recomputed, not the copies from GitHub | all OK |
| `raw data` | your downloaded files are byte-identical to ours (SHA-256) | 101 of 101 |
| `cleaning (exact)` | identical data preparation, all counts exact | all OK |
| `tuning` | the same hyper-parameters were chosen for each model | all OK (see 10.4) |
| `validation` | ROC-AUC/PR-AUC of every model on 2025 within ±0.002 | all OK |
| `test (all models)` | ROC-AUC/PR-AUC of every model on 2026 within ±0.002 | all OK |
| `ablation`, `horizon` | the extra analyses within ±0.004 | all OK |
| `final test` | same test period, size, chosen model, and final scores within ±0.002 | all OK |

### 10.2 The reference numbers to tick off by hand

| What | Our value | Your file |
|---|---|---|
| Scheduled flight legs (2025 + Jan–Sep 2026) | **12,300,617** | `outputs/tables/cleaning_log.csv` (`raw rows`) |
| Cancelled / diverted | **211,665** / **37,010** | same file |
| Flights with a LATE label | **12,088,886** | same file |
| 10 hub airports | ORD, DEN, DFW, ATL, PHX, CLT, LAX, LAS, SEA, MCO | `outputs/tables/hub_airports.csv` |
| Development flights (2025) / test flights (2026) | **2,173,909** / **1,748,813** | `outputs/tables/test_final_model.json` (`n_train`, `n_test`) |
| Features per flight | **95** | `build` log line |
| Automated tests | **28 passed** | `tests` log |
| Selected model | **LightGBM** | `outputs/experiments/selected_model.json` |
| Decision threshold | **0.31** | `outputs/experiments/threshold_selection.json` |

**Validation 2025 (Aug–Nov, 4 folds × 3 seeds, mean)**: `outputs/tables/benchmark_summary.csv`

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Majority baseline | 0.5000 | 0.2172 |
| Decision Tree | 0.8032 | 0.6525 |
| Random Forest | 0.8323 | 0.6969 |
| Logistic Regression (no PCA) | 0.7871 | 0.5608 |
| PCA + Logistic Regression | 0.7856 | 0.5573 |
| AdaBoost | 0.8247 | 0.6815 |
| Gradient Boosting (sklearn) | 0.8362 | 0.7028 |
| XGBoost | 0.8368 | 0.7049 |
| **LightGBM** | **0.8379** | **0.7055** |
| CatBoost | 0.8373 | 0.7044 |

**Test 2026 (Jan–Sep, models trained on 2025, mean of 3 seeds)**: `outputs/tables/test_summary.csv`

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Majority baseline | 0.5000 | 0.2565 |
| Decision Tree | 0.8179 | 0.7002 |
| Random Forest | 0.8404 | 0.7386 |
| Logistic Regression (no PCA) | 0.7948 | 0.6135 |
| PCA + Logistic Regression | 0.7932 | 0.6107 |
| AdaBoost | 0.8325 | 0.7226 |
| Gradient Boosting (sklearn) | 0.8445 | 0.7434 |
| XGBoost | 0.8450 | 0.7460 |
| LightGBM | 0.8461 | 0.7463 |
| CatBoost | 0.8454 | 0.7454 |

**Final model (LightGBM retrained on all of 2025, scored once on 2026)**: `outputs/tables/test_final_model.json`

| Metric | Our value |
|---|---|
| ROC-AUC | **0.8519** (95% CI 0.849–0.855) |
| PR-AUC | **0.7562** (95% CI 0.748–0.764) |
| Precision / recall / F1 at threshold 0.31 | 0.653 / 0.671 / 0.662 |
| Confusion matrix TN / FP / FN / TP | 1,140,468 / 159,714 / 147,696 / 300,935 |

**Checkpoint comparison (LightGBM, all features, PR-AUC)**: `outputs/tables/horizon_summary.csv`:
T−24 h **0.526** · T−6 h **0.562** · T−2 h **0.706** · T−1 h **0.736** · T−30 min **0.778**.

**Feature-group ablation (PR-AUC)**: `outputs/tables/ablation_summary.csv`: full model **0.706**; aircraft-rotation
features only **0.657**; everything except aircraft rotation **0.470**.

### 10.3 Manual side-by-side comparison of any file

The originals are inside git, so you can print "ours" and "yours" next to each other:

```powershell
git show HEAD:outputs/tables/test_final_model.json      # ours (original)
Get-Content outputs\tables\test_final_model.json        # yours (recomputed)

git diff --stat HEAD -- outputs reports                 # which result files changed at all
git diff HEAD -- outputs/tables/benchmark_summary.csv   # line-by-line differences of one table
```
It is **normal** that almost every file appears in `git diff`. Figures, PDFs and time stamps always differ
byte-wise. What matters are the numbers above.

### 10.4 Which differences are OK, and which are not

| You see | Meaning | Action |
|---|---|---|
| All OK | Fully reproduced. | Done |
| A few metric DIFFs of 0.002–0.005 | Different CPU / library builds: multi-threaded tree libraries are not bit-identical across machines. | Fine; mention it. |
| `tuning … different` for a model, plus DIFFs for **that model only** | Our original hyper-parameters were tuned before a small feature bug fix; on your run the corrected feature can tip a near-tie towards a neighbouring configuration. | Fine; that model's numbers should still be within ≈ 0.005. |
| `raw data` fewer than 101 identical | The source (BTS / weather archive) revised a file after 26–27 Nov 2026. | Explains small differences everywhere; mention it. |
| Any `freshness` DIFF | That result was **not** recomputed (stage skipped or failed). | Check the log; re-run from that stage. |
| `cleaning (exact)` DIFF while `raw data` is 101/101 | A real reproducibility problem. | Send us the log. |
| `tests` not `28 passed` | Setup or data problem. | Send us the log. |

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found / opens the Microsoft Store | Install Python 3.13 from python.org with "Add to PATH", then open a new terminal. |
| `running scripts is disabled on this system` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again. |
| `pip install` fails | Check `python --version` is 3.12 or 3.13; run `python -m pip install --upgrade pip` and retry. |
| Tests show `skipped` | The data was not built: run the `download` and `build` stages first. |
| `MemoryError` / freeze in `build` or `final` | Close other programs, restart from that stage (section 7). |
| Download errors | Wait, then `--from download` again (finished files are skipped). |
| `final test already executed ... refusing` during your run | You didn't use `--fresh` / didn't delete the lock: `Remove-Item outputs\experiments\FINAL_TEST_DONE`, then `--from final`. |

---

## 12. Send this back

1. `outputs\tables\reproduction_check.csv` (the full comparison),
2. the log(s): `run_log.txt` (plus `run_log_part2.txt` etc. if you had to restart),
3. the commit id from section 3,
4. your machine:
   ```powershell
   python -c "import platform, os; print(platform.platform(), platform.python_version(), os.cpu_count(), 'cores')"
   ```
   and your RAM size,
5. roughly how long the run took.

---

## 13. Afterwards: restore the original results (optional)

```powershell
git restore outputs reports notebooks       # back to the original results from GitHub
```
To free ≈ 4 GB of disk, delete `data\raw\bts`, `data\raw\weather` and `data\processed`, or the whole project folder.
