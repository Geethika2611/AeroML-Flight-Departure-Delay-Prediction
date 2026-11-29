"""Common model-specification interface used by the benchmark."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ModelSpec:
    """Everything the benchmark needs to know about one model family.

    Attributes
    ----------
    name:      display name used in tables/figures.
    preproc:   preprocessing kind (see :func:`src.models.preprocessing.make_preprocessor`).
    build:     ``build(params, seed) -> estimator`` (unfitted sklearn-compatible estimator).
    defaults:  default hyper-parameters (always evaluated as the first tuning trial).
    space:     discrete search space ``{param: [values]}`` for random search.
    """

    name: str
    preproc: str
    build: Callable[[dict, int], Any]
    defaults: dict
    space: dict = field(default_factory=dict)
