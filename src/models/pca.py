"""PCA pipeline vs. the identical classifier without PCA.

Classifier choice: L2-regularised logistic regression. PCA is a linear, variance-based
projection; pairing it with a *linear* classifier makes the comparison meaningful
(a tree ensemble would be handicapped by rotated axes for reasons unrelated to
information loss). Both arms share the same ``ohe_scaled`` preprocessing (median
imputation + indicators, one-hot, standardisation) fitted on the training fold, and
PCA itself is fitted on the training fold only.
"""
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.base import ModelSpec


def _logreg(p: dict, seed: int) -> LogisticRegression:
    return LogisticRegression(C=p.get("C", 1.0), class_weight=p.get("class_weight"), max_iter=3000,
                              random_state=seed)


def build_pca_lr(p: dict, seed: int) -> Pipeline:
    return Pipeline([("pca", PCA(n_components=p["n_components"], random_state=seed, svd_solver="full")),
                     ("clf", _logreg(p, seed))])


LOGREG_SPEC = ModelSpec(
    name="Logistic Regression (no PCA)",
    preproc="ohe_scaled",
    build=lambda p, seed: _logreg(p, seed),
    defaults={"C": 1.0, "class_weight": None},
    space={"C": [0.001, 0.01, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
)

PCA_SPEC = ModelSpec(
    name="PCA + Logistic Regression",
    preproc="ohe_scaled",
    build=build_pca_lr,
    defaults={"n_components": 0.95, "C": 1.0, "class_weight": None},
    space={"n_components": [5, 10, 20, 30, 45, 60, 0.80, 0.90, 0.95, 0.99],
           "C": [0.01, 0.1, 1.0], "class_weight": [None]},
)
