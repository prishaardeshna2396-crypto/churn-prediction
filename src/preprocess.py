"""Cleaning + preprocessing utilities.

Responsibilities:
- Coerce the messy `TotalCharges` column (which has whitespace strings) to float.
- Map the target column `Churn` from {"Yes", "No"} to {1, 0}.
- Build the sklearn ColumnTransformer used inside every model pipeline.
- Provide a stratified train/test split.
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

logger = logging.getLogger(__name__)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with type coercions and target encoding applied."""
    df = df.copy()

    # TotalCharges has " " strings for brand-new customers; coerce to float.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # SeniorCitizen is stored as 0/1 ints in the raw file but we treat it as
    # categorical so it gets one-hot encoded alongside the other flags.
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = df[config.TARGET_COL].map({"Yes": 1, "No": 0}).astype(int)

    if config.ID_COL in df.columns:
        df = df.drop(columns=[config.ID_COL])

    n_missing = df.isna().sum().sum()
    if n_missing:
        logger.info("Found %d missing values; imputation handled inside the pipeline.", n_missing)

    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate the target column from the feature matrix."""
    y = df[config.TARGET_COL]
    X = df.drop(columns=[config.TARGET_COL])
    return X, y


def stratified_split(
    X: pd.DataFrame, y: pd.Series, test_size: float = config.TEST_SIZE, seed: int = config.RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split that preserves the churn rate in both folds."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    logger.info(
        "Split: train=%d (churn=%.2f%%) | test=%d (churn=%.2f%%)",
        len(X_train), y_train.mean() * 100,
        len(X_test), y_test.mean() * 100,
    )
    return X_train, X_test, y_train, y_test


def build_preprocessor(
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Build the ColumnTransformer used by every downstream model.

    - Numeric: median-impute then standard-scale.
    - Categorical: most-frequent-impute then one-hot encode (drop unknowns).
    """
    numeric_cols = numeric_cols or list(config.NUMERIC_COLS)
    categorical_cols = categorical_cols or list(config.CATEGORICAL_COLS)

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
