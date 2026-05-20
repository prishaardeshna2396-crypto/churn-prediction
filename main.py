"""End-to-end entrypoint: download data, train, evaluate, summarize.

Run with:
    python main.py
"""
from __future__ import annotations

import logging
import sys

from src import config
from src.data_loader import load_dataset
from src.evaluate import evaluate_all
from src.train import train_all


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("main")

    logger.info("Step 1/3 - Loading dataset")
    df = load_dataset()
    logger.info("Dataset shape: %s, churn rate: %.2f%%",
                df.shape, (df[config.TARGET_COL] == "Yes").mean() * 100)

    logger.info("Step 2/3 - Training models")
    train_all()

    logger.info("Step 3/3 - Evaluating on held-out test set")
    payload = evaluate_all()

    best = payload["best_model"]
    best_metrics = payload["metrics"][best]
    logger.info("=" * 60)
    logger.info("PIPELINE COMPLETE -- Best model: %s", best)
    logger.info("  Test ROC-AUC: %.4f", best_metrics["roc_auc"])
    logger.info("  Test PR-AUC:  %.4f", best_metrics["pr_auc"])
    logger.info("  Test F1:      %.4f", best_metrics["f1"])
    logger.info("Artifacts in: models/, reports/, reports/figures/")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
