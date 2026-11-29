"""Random forest (bagged, feature-subsampled CART trees)."""
from sklearn.ensemble import RandomForestClassifier

from src.models.base import ModelSpec

SPEC = ModelSpec(
    name="Random Forest",
    preproc="ohe",
    build=lambda p, seed: RandomForestClassifier(random_state=seed, n_jobs=-1, **p),
    defaults={"n_estimators": 300, "max_depth": 16, "max_features": "sqrt", "min_samples_leaf": 20,
              "class_weight": None},
    space={
        "n_estimators": [200, 300, 500],
        "max_depth": [10, 14, 18, 24, None],
        "max_features": ["sqrt", 0.2, 0.35, 0.5],
        "min_samples_leaf": [1, 5, 20, 50, 100],
        "class_weight": [None, "balanced_subsample"],
        "max_samples": [None, 0.5],
    },
)
