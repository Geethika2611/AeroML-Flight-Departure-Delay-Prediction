"""Section builders for the final report (Markdown).

The chapters live in four modules (one per team member); this module re-exports them so that
``scripts/generate_report.py`` can import every section from one place.
"""
from scripts.report_part1_intro import abstract, introduction, problem, dataset, sources, eda, cleaning, target  # noqa: F401
from scripts.report_part2_methods import checkpoint, audit, features, split, models, tuning, pca_section  # noqa: F401
from scripts.report_part3_results import results, comparison, extra_analysis  # noqa: F401
from scripts.report_part4_closing import errors, final_test, load_config_budget, discussion, limitations, conclusion, references, appendix  # noqa: F401
from scripts.report_common import fig, pct, pm  # noqa: F401
