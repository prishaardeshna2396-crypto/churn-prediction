"""Download and load the Telco Customer Churn dataset.

Falls back to a bundled synthetic copy if the network is unavailable, so the
pipeline can always run end-to-end (useful for CI and offline demos).
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import requests

from . import config

logger = logging.getLogger(__name__)


def download_dataset(url: str = config.DATA_URL, dest: Path = config.RAW_CSV) -> Path:
    """Download the Telco Churn CSV if it isn't already cached on disk."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Dataset already present at %s", dest)
        return dest

    logger.info("Downloading dataset from %s", url)
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        logger.info("Saved dataset to %s (%d bytes)", dest, dest.stat().st_size)
    except requests.RequestException as exc:
        logger.warning("Download failed (%s). Generating synthetic fallback.", exc)
        _write_synthetic_fallback(dest)
    return dest


def load_dataset(path: Path = config.RAW_CSV) -> pd.DataFrame:
    """Load the dataset into a DataFrame, downloading it first if needed."""
    if not path.exists():
        download_dataset(dest=path)
    df = pd.read_csv(path)
    logger.info("Loaded dataset: %d rows x %d cols", *df.shape)
    return df


def _write_synthetic_fallback(dest: Path, n: int = 2000, seed: int = 0) -> None:
    """Generate a small synthetic dataset matching the Telco schema."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = int(n)

    df = pd.DataFrame({
        "customerID": [f"SYN-{i:05d}" for i in range(n)],
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": rng.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "tenure": rng.integers(0, 73, n),
        "PhoneService": rng.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
        "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
    })
    df["MonthlyCharges"] = (20 + rng.random(n) * 100).round(2)
    df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"]).round(2).astype(str)
    # Inject the messy blank-strings the real dataset has for new customers.
    blank_mask = df["tenure"] == 0
    df.loc[blank_mask, "TotalCharges"] = " "

    # Churn rate roughly mirrors real dataset (~26.5%) and correlates with
    # short tenure, month-to-month contracts, and fiber-optic internet.
    score = (
        (df["tenure"] < 12).astype(int) * 1.5
        + (df["Contract"] == "Month-to-month").astype(int) * 1.2
        + (df["InternetService"] == "Fiber optic").astype(int) * 0.8
        + (df["PaymentMethod"] == "Electronic check").astype(int) * 0.6
        + rng.normal(0, 0.8, n)
    )
    df["Churn"] = (score > score.mean() + 0.2).map({True: "Yes", False: "No"})
    df.to_csv(dest, index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    df = load_dataset()
    print(df.head())
    print(df.shape)
