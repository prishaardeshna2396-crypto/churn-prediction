"""Central configuration for the churn-prediction pipeline.

Keeping paths, columns, and hyperparameters in one place makes the pipeline
reproducible and easy to tweak without touching multiple files.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_CSV: Path = DATA_DIR / "telco_churn.csv"

# Public mirror of the IBM Telco Customer Churn dataset. The dataset is a
# widely used benchmark for binary classification of customer attrition.
DATA_URL: str = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# --- Schema ------------------------------------------------------------------
TARGET_COL: str = "Churn"
ID_COL: str = "customerID"

NUMERIC_COLS: list[str] = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_COLS: list[str] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Service columns are used to engineer a "number of services subscribed" feature.
SERVICE_COLS: list[str] = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# --- Pipeline ----------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

# Models to train. Names are used as keys in the metrics report.
MODELS_TO_TRAIN: list[str] = ["logreg", "random_forest", "xgboost"]
