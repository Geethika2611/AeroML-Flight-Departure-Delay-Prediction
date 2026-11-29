"""Stage 10: build ``reports/final_report.md`` and ``reports/final_report.pdf`` from saved artefacts.

Every number in the report is read from files written by the pipeline (tables, JSON),
so the report cannot drift from the code's actual results.
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
from reportlab.lib.units import cm
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle

from src.analysis import test_analysis
from src.features.audit import feature_audit, raw_audit
from src.features.engineering import feature_groups, model_columns
from src.models.registry import MODELS
from src.utils.config import PROJECT_ROOT, load_config, project_path
from src.utils.report_pdf import ACCENT, BODY, CAP, H1, markdown_to_pdf

T = project_path("tables")
E = project_path("experiments")
FIG = "../outputs/figures"
REPO_URL = "https://github.com/Geethika2611/AeroML-Flight-Departure-Delay-Prediction"


def J(name, base=T):
    return json.loads((base / name).read_text())


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def fig(name, caption):
    return f"![{caption}]({FIG}/{name}.png)"


# ======================================================================================
def build_markdown() -> str:
    cfg = load_config()
    S = J("eda_summary.json")
    clog = pd.read_csv(T / "cleaning_log.csv")
    bench = pd.read_csv(T / "benchmark_summary.csv")
    runs = pd.read_csv(T / "benchmark_runs.csv")
    best = J("best_params.json", E)
    sel = J("selected_model.json", E)
    thr = J("threshold_selection.json", E)
    X = pd.read_parquet(project_path("processed") / "features_T2h.parquet",
                        columns=["sched_date", "LATE", "origin", "carrier"])
    from src.models.splits import dev_test_masks, make_folds

    dev_m, test_m = dev_test_masks(X["sched_date"])
    n_dev, n_test = int(dev_m.sum()), int(test_m.sum())
    late_dev, late_test = float(X.loc[dev_m, "LATE"].mean()), float(X.loc[test_m, "LATE"].mean())
    folds = make_folds("tuning") + make_folds("eval")
    fold_rows = []
    for f in folds:
        tr, va = f.masks(X["sched_date"])
        fold_rows.append({"Fold": f.name, "Role": "tuning" if f.name.startswith("T") else "evaluation",
                          "Train window": f"{f.train_start.date()} – {f.train_end.date()}",
                          "Gap day": str((f.val_start - pd.Timedelta(days=1)).date()),
                          "Validation window": f"{f.val_start.date()} – {f.val_end.date()}",
                          "Train flights": f"{int(tr.sum()):,}", "Validation flights": f"{int(va.sum()):,}",
                          "Val. LATE rate": pct(X.loc[va, "LATE"].mean())})
    fold_rows.append({"Fold": "TEST", "Role": "final hold-out", "Train window": f"{cfg['split']['model_start']} – "
                      f"{cfg['split']['dev_end']}", "Gap day": cfg["split"]["gap_days"][0],
                      "Validation window": f"{cfg['split']['test_start']} – {cfg['split']['test_end']}",
                      "Train flights": f"{n_dev:,}", "Validation flights": f"{n_test:,}",
                      "Val. LATE rate": pct(late_test)})
    hubs = pd.read_csv(T / "hub_airports.csv")
    cols = model_columns(pd.read_parquet(project_path("processed") / "features_T2h.parquet").head(3))
    groups = feature_groups(cols)
    extra = J("extra_analysis.json")
    test_sum = pd.read_csv(T / "test_summary.csv")
    final = J("test_final_model.json")
    tA = J("test_analysis.json")
    manifest = J("download_manifest.json", project_path("raw_meta"))
    dl_dates = sorted({v["downloaded_utc"][:10] for v in manifest.values()})

    sections = [
        abstract(S, bench, sel, final, tA, n_test, cfg),
        introduction(),
        problem(cfg),
        dataset(S, hubs, cfg),
        sources(dl_dates),
        eda(S),
        cleaning(clog, S),
        target(),
        checkpoint(),
        audit(cols, groups),
        features(groups),
        split(fold_rows, cfg, n_dev, n_test, late_dev, late_test),
        models(best),
        tuning(best),
        pca_section(extra),
        results(bench, runs),
        comparison(bench, sel, extra),
        extra_analysis(extra),
        errors(extra),
        final_test(test_sum, final, tA, sel, thr, n_test, cfg),
        discussion(extra, final, bench, sel),
        limitations(),
        conclusion(bench, sel, final, extra),
        references(),
        appendix(cols, best),
    ]
    return "\n\n".join(sections)


# ======================================================================================
# The section functions below are completed with the narrative once results exist.
# ======================================================================================
from scripts.report_sections import (abstract, appendix, audit, checkpoint, cleaning, comparison, conclusion,  # noqa: E402
                                     dataset, discussion, eda, errors, extra_analysis, features, final_test,
                                     introduction, limitations, models, pca_section, problem, references, results,
                                     sources, split, target, tuning)


def title_page(cfg) -> list:
    from reportlab.lib.styles import ParagraphStyle

    big = ParagraphStyle("big", parent=H1, fontSize=24, leading=30, textColor=ACCENT, alignment=1)
    sub = ParagraphStyle("sub", parent=BODY, fontSize=13, leading=18, alignment=1)
    small = ParagraphStyle("small", parent=BODY, fontSize=10, leading=14, alignment=1)
    repo = f"GitHub repository: {REPO_URL}" if REPO_URL else "GitHub repository: to be added on publication"
    return [Spacer(1, 5 * cm), Paragraph("Will This Flight Leave Late?", big), Spacer(1, 0.4 * cm),
            Paragraph("Flight Departure Delay Prediction at a Fixed Checkpoint Before Departure", sub),
            Spacer(1, 1.2 * cm),
            Paragraph("Machine Learning Project Report", small),
            Paragraph("Data: U.S. BTS On-Time Performance 2025 (development) and Jan-Sep 2026 (test) + IEM/NOAA METAR weather", small),
            Spacer(1, 0.6 * cm), Paragraph(repo, small), Spacer(1, 0.4 * cm),
            Paragraph(f"Report generated {date.today().isoformat()}", small), PageBreak()]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-test-analysis", action="store_true",
                    help="reuse saved test-period analysis (bootstrap is slow)")
    if not ap.parse_args().skip_test_analysis or not (T / "test_analysis.json").exists():
        test_analysis.run()
    md = build_markdown()
    rep = project_path("reports")
    (rep / "final_report.md").write_text(md, encoding="utf-8")
    markdown_to_pdf(md, rep / "final_report.pdf", rep, "Will This Flight Leave Late? - Final Report",
                    title_page(load_config()))
    print("report written:", rep / "final_report.pdf")


if __name__ == "__main__":
    main()
