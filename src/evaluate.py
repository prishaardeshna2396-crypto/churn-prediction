"""Evaluate fitted pipelines on the held-out test set and save figures."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend - critical for CI / sandbox runs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from . import config

logger = logging.getLogger(__name__)


def _metrics_for(y_true: pd.Series, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


def evaluate_all() -> Dict[str, Dict]:
    """Evaluate every saved pipeline on the held-out test set."""
    test_blob = joblib.load(config.MODELS_DIR / "test_set.joblib")
    X_test, y_test = test_blob["X_test"], test_blob["y_test"]

    metrics: Dict[str, Dict] = {}
    roc_data: Dict[str, tuple] = {}
    pr_data: Dict[str, tuple] = {}

    for name in config.MODELS_TO_TRAIN:
        path = config.MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            logger.warning("Model %s not found at %s -- skipping.", name, path)
            continue
        pipe = joblib.load(path)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        metrics[name] = _metrics_for(y_test, y_pred, y_proba)
        logger.info(
            "[%s] test ROC-AUC=%.4f  PR-AUC=%.4f  F1=%.4f",
            name, metrics[name]["roc_auc"], metrics[name]["pr_auc"], metrics[name]["f1"],
        )

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_data[name] = (fpr, tpr, metrics[name]["roc_auc"])
        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        pr_data[name] = (rec, prec, metrics[name]["pr_auc"])

    _plot_roc(roc_data, config.FIGURES_DIR / "roc_curves.png")
    _plot_pr(pr_data, config.FIGURES_DIR / "pr_curves.png")

    # Pick the best model by test ROC-AUC and save the choice alongside metrics.
    best_name = max(metrics, key=lambda n: metrics[n]["roc_auc"])
    payload = {"best_model": best_name, "metrics": metrics}
    (config.REPORTS_DIR / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))
    logger.info("Best model: %s (ROC-AUC=%.4f)", best_name, metrics[best_name]["roc_auc"])

    _plot_confusion(metrics[best_name]["confusion_matrix"], best_name,
                    config.FIGURES_DIR / "confusion_matrix.png")
    _plot_feature_importance(best_name)

    return payload


def _plot_roc(roc_data: Dict[str, tuple], dest: Path) -> None:
    plt.figure(figsize=(7, 5))
    for name, (fpr, tpr, auc) in roc_data.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Test Set"); plt.legend(); plt.tight_layout()
    plt.savefig(dest, dpi=120); plt.close()


def _plot_pr(pr_data: Dict[str, tuple], dest: Path) -> None:
    plt.figure(figsize=(7, 5))
    for name, (rec, prec, ap) in pr_data.items():
        plt.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curves - Test Set"); plt.legend(); plt.tight_layout()
    plt.savefig(dest, dpi=120); plt.close()


def _plot_confusion(cm: List[List[int]], name: str, dest: Path) -> None:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Stay", "Churn"]); ax.set_yticklabels(["Stay", "Churn"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {name}")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(dest, dpi=120); plt.close(fig)


def _plot_feature_importance(model_name: str, top_k: int = 15) -> None:
    """Plot top-K feature importances when the underlying estimator exposes them."""
    pipe = joblib.load(config.MODELS_DIR / f"{model_name}.joblib")
    estimator = pipe.named_steps["model"]
    preproc = pipe.named_steps["preprocessor"]

    try:
        feature_names = preproc.get_feature_names_out()
    except Exception:
        logger.warning("Could not retrieve feature names; skipping importance plot.")
        return

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_).ravel()
    else:
        logger.info("Estimator %s exposes no importances -- skipping.", model_name)
        return

    order = np.argsort(importances)[::-1][:top_k]
    names = [feature_names[i] for i in order][::-1]
    vals = importances[order][::-1]

    plt.figure(figsize=(8, 0.4 * len(names) + 1))
    plt.barh(names, vals)
    plt.xlabel("Importance")
    plt.title(f"Top {top_k} features - {model_name}")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s | %(message)s")
    evaluate_all()
