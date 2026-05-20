"""Train, cross-validate, and persist churn-prediction models.

Pipeline structure:
    raw_df --> clean_dataset --> stratified_split
                                  |
                  feature_engineer + preprocessor + model
                  (all wrapped in a single sklearn Pipeline so train/test
                   leakage is impossible)
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from . import config
from .data_loader import load_dataset
from .features import ChurnFeatureEngineer, engineered_column_lists
from .models import get_model
from .preprocess import build_preprocessor, clean_dataset, split_features_target, stratified_split

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    name: str
    pipeline: Pipeline
    cv_auc_mean: float
    cv_auc_std: float
    extra: Dict[str, Any] = field(default_factory=dict)


def build_pipeline(model_name: str, X_sample: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    """Assemble feature engineering + preprocessing + estimator into one pipeline."""
    numeric_cols, categorical_cols = engineered_column_lists()
    preprocessor = build_preprocessor(numeric_cols=numeric_cols, categorical_cols=categorical_cols)

    estimator = get_model(model_name)
    # For XGBoost, set scale_pos_weight from the training class ratio to handle imbalance.
    if model_name == "xgboost":
        n_neg = int((y_train == 0).sum())
        n_pos = int((y_train == 1).sum())
        estimator.set_params(scale_pos_weight=max(n_neg / max(n_pos, 1), 1.0))

    return Pipeline([
        ("features", ChurnFeatureEngineer()),
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def train_one(model_name: str, X_train: pd.DataFrame, y_train: pd.Series) -> TrainResult:
    """Cross-validate then refit on the full training set."""
    pipeline = build_pipeline(model_name, X_train, y_train)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    logger.info("[%s] CV ROC-AUC: %.4f +/- %.4f", model_name, scores.mean(), scores.std())

    pipeline.fit(X_train, y_train)
    return TrainResult(
        name=model_name,
        pipeline=pipeline,
        cv_auc_mean=float(scores.mean()),
        cv_auc_std=float(scores.std()),
        extra={"cv_fold_scores": [float(s) for s in scores]},
    )


def train_all() -> Dict[str, TrainResult]:
    """Run the full training loop and return results keyed by model name."""
    df = load_dataset()
    df = clean_dataset(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = stratified_split(X, y)

    results: Dict[str, TrainResult] = {}
    for name in config.MODELS_TO_TRAIN:
        logger.info("Training %s ...", name)
        results[name] = train_one(name, X_train, y_train)

    # Persist every fitted pipeline plus the held-out test set for evaluation.
    for name, res in results.items():
        joblib.dump(res.pipeline, config.MODELS_DIR / f"{name}.joblib")

    joblib.dump(
        {"X_test": X_test, "y_test": y_test},
        config.MODELS_DIR / "test_set.joblib",
    )

    # CV summary that's easy to drop into a README or resume bullet.
    summary = {
        name: {
            "cv_auc_mean": res.cv_auc_mean,
            "cv_auc_std": res.cv_auc_std,
            "cv_fold_scores": res.extra["cv_fold_scores"],
        }
        for name, res in results.items()
    }
    (config.REPORTS_DIR / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    logger.info("Saved CV summary to %s", config.REPORTS_DIR / "cv_summary.json")

    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    train_all()
