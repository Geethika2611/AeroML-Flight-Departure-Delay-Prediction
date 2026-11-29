"""Create and execute the walkthrough notebooks in ``notebooks/``.

The notebooks are thin, executed narratives over the ``src`` package: they load the saved
artefacts of the pipeline (so they run in minutes) and show the key tables and figures.
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import sys, json, pathlib
ROOT = pathlib.Path.cwd().parent
sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 200)
T = ROOT / 'outputs' / 'tables'; F = ROOT / 'outputs' / 'figures'
def fig(name): display(Image(filename=str(F / f'{name}.png'), width=900))"""

BOOKS = {
    "01_data_understanding.ipynb": [
        ("md", "# 01 · Data understanding\nBTS Reporting Carrier On-Time Performance, January 2025 – September 2026 (21 monthly files; 2025 = development, 2026 = test), "
               "plus IEM METAR weather. This notebook inspects the cleaned national table and the download provenance."),
        ("code", SETUP),
        ("code", "manifest = json.loads((ROOT/'data/raw/meta/download_manifest.json').read_text())\n"
                 "pd.DataFrame(manifest.values())[['file','bytes','downloaded_utc','sha256']].head(14)"),
        ("code", "fl = pd.read_parquet(ROOT/'data/processed/flights_national.parquet')\nprint(fl.shape)\nfl.head()"),
        ("code", "fl.dtypes.to_frame('dtype').T"),
        ("code", "summary = json.loads((T/'eda_summary.json').read_text())\n"
                 "{k: summary[k] for k in ['national_rows_dev','national_eligible_dev','n_airports','n_carriers',"
                 "'n_routes','n_tails','tail_missing_rate','cancel_rate','divert_rate','late_rate_national','late_rate_hubs']}"),
        ("code", "fl[['dep_delay','arr_delay','taxi_out','crs_elapsed','distance']].describe().T"),
        ("code", "pd.read_csv(T/'hub_airports.csv')"),
    ],
    "02_eda.ipynb": [
        ("md", "# 02 · Exploratory data analysis\nDevelopment period only (calendar year 2025); the 2026 test period is not inspected."),
        ("code", SETUP),
        *[("code", f"fig('{n}')") for n in ["eda_01_delay_distribution", "eda_02_hour_dow", "eda_03_time_series",
                                            "eda_04_airports_carriers", "eda_05_route_heatmap", "eda_06_delay_causes",
                                            "eda_07_propagation", "eda_08_missingness", "eda_09_correlation"]],
        ("code", "pd.read_csv(T/'feature_spearman_with_late.csv', index_col=0)"),
    ],
    "03_data_cleaning.ipynb": [
        ("md", "# 03 · Data cleaning and target construction\nEvery cleaning step with its row count and reason "
               "(`src/data/cleaning.py`). Target: LATE = 1 iff actual gate departure - scheduled departure >= 15 min."),
        ("code", SETUP),
        ("code", "pd.read_csv(T/'cleaning_log.csv')"),
        ("code", "fl = pd.read_parquet(ROOT/'data/processed/flights_national.parquet')\n"
                 "e = fl[fl.target_eligible]\n"
                 "assert ((e.dep_delay >= 15).astype(int) == e.LATE).all()\n"
                 "assert (e.LATE[e.DepDel15.notna()] == e.DepDel15[e.DepDel15.notna()]).all()\n"
                 "assert not fl.loc[fl.cancelled, 'target_eligible'].any()\n"
                 "print('target assertions passed')"),
        ("code", "# manual inspection of sample records (incl. overnight / cross-midnight cases)\n"
                 "cols=['sched_dep_local','carrier','flight_num','origin','dest','dep_delay','t_sched_dep','t_act_dep','LATE','diverted']\n"
                 "pd.concat([e.sample(5, random_state=1)[cols], e[e.dep_delay > 600].head(3)[cols], fl[fl.diverted].head(2)[cols]])"),
    ],
    "04_feature_engineering.ipynb": [
        ("md", "# 04 · Checkpoint features, column audit and leakage checks\nFeatures are computed at T = 2 h before "
               "scheduled departure (and at 24 h, 6 h, 1 h, 30 min for the horizon study)."),
        ("code", SETUP),
        ("code", "from src.features.audit import feature_audit, raw_audit\nraw_audit()"),
        ("code", "a = feature_audit(); X = pd.read_parquet(ROOT/'data/processed/features_T2h.parquet').head(1000)\n"
                 "from src.features.engineering import model_columns\ncols = model_columns(X)\n"
                 "a[a.column.isin(cols)].groupby(['group','category']).size()"),
        ("code", "a[a.column.isin(cols)]"),
        ("code", "X[cols].describe().T.head(40)"),
        ("code", "pd.read_csv(T/'feature_missingness.csv', index_col=0).head(20)"),
        ("md", "The automated leakage tests (`tests/test_leakage.py`) corrupt every event after a cut time C and "
               "require bit-identical features for all flights with T <= C; a planted leak is detected (negative control)."),
    ],
    "05_model_benchmarking.ipynb": [
        ("md", "# 05 · Model benchmarking\nTuning folds (Jun, Jul) select hyper-parameters; evaluation folds (Aug-Nov) x 3 "
               "seeds give the benchmark. Same training cap, folds and metrics for every model."),
        ("code", SETUP),
        ("code", "json.loads((ROOT/'outputs/experiments/best_params.json').read_text())"),
        ("code", "display(Markdown((T/'benchmark_table.md').read_text(encoding='utf-8')))"),
        ("code", "pd.read_csv(T/'benchmark_runs.csv')[['model','fold','seed','roc_auc','pr_auc','brier','fit_seconds']]"),
        ("code", "json.loads((ROOT/'outputs/experiments/selected_model.json').read_text())"),
        *[("code", f"fig('{n}')") for n in ["m01_decision_tree_depth_pruning", "m02_pca_explained_variance",
                                            "p01_roc_pr_curves", "p02_calibration", "p04_confusion_matrices",
                                            "p08_stability_folds"]],
        ("code", "pd.read_csv(T/'test_summary.csv')[['model_name','roc_auc_mean','roc_auc_std','pr_auc_mean','pr_auc_std']]"),
        ("code", "json.loads((T/'test_final_model.json').read_text())"),
    ],
    "06_extra_analysis.ipynb": [
        ("md", "# 06 · Extra analysis\nInformation horizon, feature-group ablation, SHAP, congestion & weather, "
               "delay propagation, thresholds, novel metrics, imbalance, stability, error analysis, test-period analysis."),
        ("code", SETUP),
        *[("code", f"fig('{n}')") for n in ["x01_information_horizon", "x02_feature_group_ablation", "m03_shap_summary",
                                            "m04_shap_groups", "m05_shap_dependence", "m06_shap_individual",
                                            "m07_importance_comparison", "p07_congestion_weather",
                                            "p09_propagation_absorption", "p03_thresholds",
                                            "p05_novel_delay_capture_severity", "x03_learning_curve",
                                            "p06_error_segments", "t01_test_monthly_ageing", "t03_test_weekly",
                                            "t02_val_vs_test", "x00_split_timeline"]],
        ("code", "pd.read_csv(T/'horizon_summary.csv')"),
        ("code", "pd.read_csv(T/'ablation_summary.csv')"),
        ("code", "pd.read_csv(T/'imbalance_summary.csv')"),
        ("code", "pd.read_csv(T/'test_monthly.csv')"),
        ("code", "json.loads((T/'test_analysis.json').read_text())"),
    ],
}


def main() -> None:
    NB.mkdir(exist_ok=True)
    for name, cells in BOOKS.items():
        nb = new_notebook(cells=[new_markdown_cell(c) if t == "md" else new_code_cell(c) for t, c in cells])
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(NB)}}).execute()
        nbformat.write(nb, NB / name)
        print("executed", name)


if __name__ == "__main__":
    main()
