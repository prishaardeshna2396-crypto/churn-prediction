"""Model registry.

Each entry is a callable returning a fresh, unfitted sklearn-compatible
estimator. Keeping the registry in one place makes it trivial to add or remove
models from the training run.
"""
from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from . import config


def get_model(name: str):
    """Return a fresh, unfitted estimator for the given name."""
    name = name.lower()
    if name == "logreg":
        return LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            solver="liblinear",
            random_state=config.RANDOM_STATE,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
    if name == "xgboost":
        # scale_pos_weight is set inside train.py once we know the class ratio.
        return XGBClassifier(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            eval_metric="auc",
            tree_method="hist",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )
    raise ValueError(f"Unknown model name: {name!r}")
