"""Domain-driven feature engineering for the churn dataset.

These features encode business intuition about why customers leave:
- Tenure buckets capture lifecycle stages (new / growing / loyal).
- Service counts measure how embedded the customer is in the product.
- Charge-per-tenure flags pricing surprises that often precede churn.
"""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds engineered features to the input DataFrame.

    Implemented as an sklearn transformer so it can sit inside a Pipeline and
    be serialized with joblib alongside the model.
    """

    # Categorical feature names this transformer produces.
    NEW_CATEGORICAL: tuple[str, ...] = ("TenureBucket",)
    # Numeric feature names this transformer produces.
    NEW_NUMERIC: tuple[str, ...] = ("NumServices", "AvgChargePerMonth", "ChargeRatio")

    def fit(self, X: pd.DataFrame, y=None):  # noqa: ARG002
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()

        # Lifecycle bucket. Boundaries chosen to roughly split into quartiles.
        X["TenureBucket"] = pd.cut(
            X["tenure"],
            bins=[-0.1, 12, 24, 48, 100],
            labels=["0-12m", "12-24m", "24-48m", "48m+"],
        ).astype(str)

        # Count of add-on services the customer subscribes to (0-8).
        service_flags = X[list(config.SERVICE_COLS)].apply(
            lambda col: col.map(lambda v: 1 if v == "Yes" else 0)
        )
        X["NumServices"] = service_flags.sum(axis=1)

        # Average monthly spend across the customer's lifetime. For brand-new
        # customers (tenure==0, TotalCharges NaN) we fall back to MonthlyCharges.
        total = pd.to_numeric(X["TotalCharges"], errors="coerce")
        tenure_safe = X["tenure"].replace(0, 1)
        X["AvgChargePerMonth"] = (total / tenure_safe).fillna(X["MonthlyCharges"])

        # Pricing-surprise ratio: current monthly bill vs. lifetime average.
        # Customers whose recent bill jumped well above their historical
        # average are at higher churn risk.
        X["ChargeRatio"] = (X["MonthlyCharges"] / X["AvgChargePerMonth"].replace(0, 1)).clip(0, 10)

        return X


def engineered_column_lists() -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) after engineering is applied."""
    numeric_cols = list(config.NUMERIC_COLS) + list(ChurnFeatureEngineer.NEW_NUMERIC)
    categorical_cols = list(config.CATEGORICAL_COLS) + list(ChurnFeatureEngineer.NEW_CATEGORICAL)
    return numeric_cols, categorical_cols
