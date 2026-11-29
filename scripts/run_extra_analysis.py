"""Stage 7: extra analysis (development data only; runs before the final test).

Usage::

    python -m scripts.run_extra_analysis                 # everything
    python -m scripts.run_extra_analysis --only shap horizon
"""
from __future__ import annotations

import argparse
import json

from src.analysis import experiments, model_analysis, prediction_analysis
from src.utils.config import project_path
from src.utils.logging import get_logger

log = get_logger("extra")

STEPS = ["predictions", "tree", "pca", "shap", "imbalance", "learning", "ablation", "horizon"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=STEPS)
    args = ap.parse_args()
    path = project_path("tables") / "extra_analysis.json"
    res = json.loads(path.read_text()) if path.exists() else {}

    def keep(key, value):
        res[key] = value
        path.write_text(json.dumps(res, indent=2, default=str))
        log.info("finished %s", key)

    if "predictions" in args.only:
        sel = json.loads((project_path("experiments") / "selected_model.json").read_text())["model"]
        P = prediction_analysis.load_predictions()
        keep("curves", prediction_analysis.curves(P, sel))
        thr = prediction_analysis.thresholds(P, sel)
        keep("thresholds", thr)
        keep("novel_metrics", prediction_analysis.delay_capture(P))
        keep("errors", prediction_analysis.error_analysis(P, sel, thr["threshold"]))
        keep("congestion_weather", prediction_analysis.congestion_weather(P, sel))
        keep("propagation", prediction_analysis.propagation(P, sel))
        keep("stability", prediction_analysis.stability())
    if "tree" in args.only:
        keep("tree", model_analysis.tree_depth_pruning())
    if "pca" in args.only:
        keep("pca", model_analysis.pca_explained_variance())
    if "shap" in args.only:
        keep("shap", model_analysis.shap_and_importance())
    if "imbalance" in args.only:
        keep("imbalance", experiments.class_imbalance().round(4).to_dict("records"))
    if "learning" in args.only:
        keep("learning_curve", experiments.learning_curve().round(4).to_dict("records"))
    if "ablation" in args.only:
        keep("ablation", experiments.ablation().round(4).to_dict("records"))
    if "horizon" in args.only:
        keep("horizon", experiments.horizon().round(4).to_dict("records"))


if __name__ == "__main__":
    main()
