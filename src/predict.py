"""Inference utility -- loads the best saved pipeline and scores new customers."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from . import config
from .preprocess import clean_dataset

logger = logging.getLogger(__name__)


def _resolve_best_model() -> str:
    """Read reports/metrics.json (written by evaluate.py) to find the best model."""
    metrics_path = config.REPORTS_DIR / "metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text())
        return payload.get("best_model", config.MODELS_TO_TRAIN[-1])
    return config.MODELS_TO_TRAIN[-1]


def predict(input_csv: Path, output_csv: Path | None = None, model_name: str | None = None) -> pd.DataFrame:
    """Score customers in `input_csv` and (optionally) write predictions to disk."""
    model_name = model_name or _resolve_best_model()
    pipeline = joblib.load(config.MODELS_DIR / f"{model_name}.joblib")
    logger.info("Loaded model %s", model_name)

    raw = pd.read_csv(input_csv)
    ids = raw[config.ID_COL] if config.ID_COL in raw.columns else pd.Series(range(len(raw)), name="row")
    df = clean_dataset(raw)
    # `clean_dataset` will create a `Churn` column of NaNs if the input has the
    # raw label. Drop it for safety -- we only want features.
    if config.TARGET_COL in df.columns:
        df = df.drop(columns=[config.TARGET_COL])

    proba = pipeline.predict_proba(df)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = pd.DataFrame({
        config.ID_COL: ids,
        "churn_probability": proba.round(4),
        "churn_prediction": pred,
    })

    if output_csv is not None:
        out.to_csv(output_csv, index=False)
        logger.info("Wrote %d predictions to %s", len(out), output_csv)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Score customers with the trained churn model.")
    parser.add_argument("input_csv", type=Path, help="Path to a CSV with raw Telco-style columns.")
    parser.add_argument("--output", type=Path, default=None, help="Where to save predictions.")
    parser.add_argument("--model", type=str, default=None, help="Override the model name (logreg/random_forest/xgboost).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    df = predict(args.input_csv, args.output, args.model)
    if args.output is None:
        print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
