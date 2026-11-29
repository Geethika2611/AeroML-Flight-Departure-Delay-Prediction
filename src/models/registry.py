"""Registry of all benchmark models (order = order in tables)."""
from src.models import baseline, boosting, decision_tree, pca, random_forest

MODELS = {
    "majority": baseline.SPEC,
    "decision_tree": decision_tree.SPEC,
    "random_forest": random_forest.SPEC,
    "logreg": pca.LOGREG_SPEC,
    "pca_logreg": pca.PCA_SPEC,
    "adaboost": boosting.ADA_SPEC,
    "gradient_boosting": boosting.GB_SPEC,
    "xgboost": boosting.XGB_SPEC,
    "lightgbm": boosting.LGBM_SPEC,
    "catboost": boosting.CAT_SPEC,
}
