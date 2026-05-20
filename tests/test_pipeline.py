"""Smoke tests for the churn pipeline.

These won't catch every bug but they assert the contract:
- cleaning produces a numeric 0/1 target;
- the engineered transformer adds the expected columns;
- a tiny pipeline can fit on a synthetic sample without errors.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src import config
from src.data_loader import _write_synthetic_fallback
from src.features import ChurnFeatureEngineer
from src.preprocess import clean_dataset, split_features_target


@pytest.fixture(scope="module")
def synthetic_df(tmp_path_factory) -> pd.DataFrame:
    dest = tmp_path_factory.mktemp("data") / "synthetic.csv"
    _write_synthetic_fallback(dest, n=400)
    return pd.read_csv(dest)


def test_clean_dataset_targets_are_binary(synthetic_df):
    df = clean_dataset(synthetic_df)
    assert set(df[config.TARGET_COL].unique()).issubset({0, 1})
    assert df[config.TARGET_COL].dtype.kind in "iu"  # integer
    assert "TotalCharges" in df.columns
    assert df["TotalCharges"].dtype.kind == "f"  # coerced to float


def test_feature_engineer_adds_expected_columns(synthetic_df):
    df = clean_dataset(synthetic_df)
    X, _ = split_features_target(df)
    fe = ChurnFeatureEngineer()
    out = fe.fit_transform(X)
    for col in ("TenureBucket", "NumServices", "AvgChargePerMonth", "ChargeRatio"):
        assert col in out.columns


def test_pipeline_fits_end_to_end(synthetic_df):
    from src.train import build_pipeline

    df = clean_dataset(synthetic_df)
    X, y = split_features_target(df)
    pipe = build_pipeline("logreg", X, y)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X.head(20))[:, 1]
    assert proba.shape == (20,)
    assert ((proba >= 0) & (proba <= 1)).all()
