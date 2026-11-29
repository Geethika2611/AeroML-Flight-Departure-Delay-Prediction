"""Boosting family: AdaBoost, sklearn Gradient Boosting, XGBoost, LightGBM, CatBoost.

* AdaBoost and sklearn GradientBoosting consume the imputed one-hot matrix.
* XGBoost and LightGBM consume NaN natively and use native categorical splits on
  carrier / origin / destination (``category`` dtype learned on the training fold).
* CatBoost uses its own ordered target statistics for the categorical columns,
  computed with a random ordering permutation *within the training fold*, which
  avoids the target leakage of naive target encoding.

The number of trees is a tuned hyper-parameter: early stopping on a validation fold
would let validation labels steer model fitting.
"""
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.models.base import ModelSpec


def _ada(p: dict, seed: int) -> AdaBoostClassifier:
    base = DecisionTreeClassifier(max_depth=p["base_depth"], min_samples_leaf=p.get("base_min_leaf", 50),
                                  random_state=seed)
    return AdaBoostClassifier(estimator=base, n_estimators=p["n_estimators"],
                              learning_rate=p["learning_rate"], random_state=seed)


ADA_SPEC = ModelSpec(
    name="AdaBoost",
    preproc="ohe",
    build=_ada,
    defaults={"base_depth": 2, "n_estimators": 200, "learning_rate": 0.5, "base_min_leaf": 50},
    space={"base_depth": [1, 2, 3], "n_estimators": [100, 200, 400],
           "learning_rate": [0.1, 0.3, 0.5, 1.0], "base_min_leaf": [1, 50, 200]},
)

GB_SPEC = ModelSpec(
    name="Gradient Boosting (sklearn)",
    preproc="ohe",
    build=lambda p, seed: GradientBoostingClassifier(random_state=seed, **p),
    defaults={"n_estimators": 200, "learning_rate": 0.1, "max_depth": 4, "subsample": 0.8,
              "min_samples_leaf": 50, "max_features": None},
    space={"n_estimators": [150, 250, 400], "learning_rate": [0.05, 0.1, 0.2],
           "max_depth": [3, 4, 5, 6], "subsample": [0.6, 0.8, 1.0], "min_samples_leaf": [20, 50, 200],
           "max_features": [None, 0.5]},
)

XGB_SPEC = ModelSpec(
    name="XGBoost",
    preproc="native",
    build=lambda p, seed: XGBClassifier(random_state=seed, n_jobs=-1, tree_method="hist",
                                        enable_categorical=True, max_cat_to_onehot=1,
                                        eval_metric="logloss", **p),
    defaults={"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
              "colsample_bytree": 0.8, "min_child_weight": 5, "reg_lambda": 1.0, "reg_alpha": 0.0,
              "scale_pos_weight": 1.0},
    space={"n_estimators": [300, 500, 800], "learning_rate": [0.02, 0.05, 0.1],
           "max_depth": [4, 6, 8], "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.5, 0.7, 0.9],
           "min_child_weight": [1, 5, 20], "reg_lambda": [0.5, 1.0, 5.0], "reg_alpha": [0.0, 0.5, 2.0],
           "scale_pos_weight": [1.0, 3.0]},
)

LGBM_SPEC = ModelSpec(
    name="LightGBM",
    preproc="native",
    build=lambda p, seed: LGBMClassifier(random_state=seed, n_jobs=-1, verbose=-1, **p),
    defaults={"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 50,
              "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
              "is_unbalance": False},
    space={"n_estimators": [300, 500, 800], "learning_rate": [0.02, 0.05, 0.1],
           "num_leaves": [31, 63, 127, 255], "min_child_samples": [20, 50, 200, 500],
           "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1], "colsample_bytree": [0.5, 0.7, 0.9],
           "reg_lambda": [0.0, 1.0, 5.0], "is_unbalance": [False, True], "cat_smooth": [10, 50]},
)

CAT_SPEC = ModelSpec(
    name="CatBoost",
    preproc="catboost",
    build=lambda p, seed: CatBoostClassifier(random_seed=seed, thread_count=-1, verbose=0,
                                             allow_writing_files=False,
                                             cat_features=["carrier", "origin", "dest"], **p),
    defaults={"iterations": 600, "learning_rate": 0.08, "depth": 6, "l2_leaf_reg": 3.0,
              "auto_class_weights": None},
    space={"iterations": [400, 700, 1000], "learning_rate": [0.03, 0.06, 0.1],
           "depth": [4, 6, 8], "l2_leaf_reg": [1.0, 3.0, 10.0], "auto_class_weights": [None, "Balanced"],
           "border_count": [128, 254]},
)
