"""Majority-class baseline.

``DummyClassifier(strategy="prior")`` always predicts the majority class (LATE=0) and
outputs the training prevalence as a constant probability. A constant score yields
ROC-AUC = 0.5 and PR-AUC = prevalence of the evaluation set - the reference points
every real model must beat. Its accuracy (~76%) shows why accuracy alone is
misleading under a 24:76 class imbalance.
"""
from sklearn.dummy import DummyClassifier

from src.models.base import ModelSpec

SPEC = ModelSpec(
    name="Majority baseline",
    preproc="ohe",
    build=lambda p, seed: DummyClassifier(strategy="prior"),
    defaults={},
)
