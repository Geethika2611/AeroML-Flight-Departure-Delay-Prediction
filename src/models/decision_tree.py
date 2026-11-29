"""Decision tree (CART).

Tuned over depth, leaf size, split criterion, class weighting and minimal
cost-complexity pruning (``ccp_alpha``). Depth limits (pre-pruning) and
cost-complexity pruning (post-pruning) both control the variance of a single tree;
their separate effects are shown by the depth / pruning curves produced in
``scripts/run_tuning.py``.
"""
from sklearn.tree import DecisionTreeClassifier

from src.models.base import ModelSpec

SPEC = ModelSpec(
    name="Decision Tree",
    preproc="ohe",
    build=lambda p, seed: DecisionTreeClassifier(random_state=seed, **p),
    defaults={"max_depth": 8, "min_samples_leaf": 100, "criterion": "gini", "ccp_alpha": 0.0,
              "class_weight": None},
    space={
        "max_depth": [4, 6, 8, 10, 12, 16, 20, None],
        "min_samples_leaf": [20, 50, 100, 200, 500, 1000],
        "min_samples_split": [2, 50, 200],
        "criterion": ["gini", "entropy"],
        "ccp_alpha": [0.0, 1e-5, 3e-5, 1e-4, 3e-4],
        "class_weight": [None, "balanced"],
    },
)
