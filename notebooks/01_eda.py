"""Quick exploratory data analysis script.

Run from the project root with:
    python -m notebooks.01_eda
Generates plots in reports/figures/eda/.

Convert to a Jupyter notebook with `jupytext --to ipynb notebooks/01_eda.py`
if you want the recruiter-friendly .ipynb version.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.data_loader import load_dataset
from src.preprocess import clean_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

EDA_DIR = config.FIGURES_DIR / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def main() -> None:
    df = load_dataset()
    df = clean_dataset(df)
    logger.info("Shape: %s | Churn rate: %.2f%%", df.shape, df["Churn"].mean() * 100)

    # 1. Overall churn distribution
    fig, ax = plt.subplots(figsize=(4, 3))
    df["Churn"].map({0: "Stay", 1: "Churn"}).value_counts().plot(kind="bar", ax=ax, color=["#3a7", "#c44"])
    ax.set_title("Class distribution"); ax.set_ylabel("Customers")
    fig.tight_layout(); fig.savefig(EDA_DIR / "class_distribution.png", dpi=120); plt.close(fig)

    # 2. Tenure vs churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df.assign(Churn=df["Churn"].map({0:"Stay",1:"Churn"})),
                 x="tenure", hue="Churn", multiple="stack", bins=24, ax=ax,
                 palette={"Stay": "#3a7", "Churn": "#c44"})
    ax.set_title("Tenure distribution by churn"); fig.tight_layout()
    fig.savefig(EDA_DIR / "tenure_by_churn.png", dpi=120); plt.close(fig)

    # 3. Monthly charges vs churn
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df.assign(Churn=df["Churn"].map({0:"Stay",1:"Churn"})),
                x="Churn", y="MonthlyCharges", hue="Churn", ax=ax, legend=False,
                palette={"Stay": "#3a7", "Churn": "#c44"}, order=["Stay","Churn"])
    ax.set_title("Monthly charges by churn"); fig.tight_layout()
    fig.savefig(EDA_DIR / "monthly_charges_by_churn.png", dpi=120); plt.close(fig)

    # 4. Churn rate by contract type
    fig, ax = plt.subplots(figsize=(6, 4))
    rates = df.groupby("Contract")["Churn"].mean().sort_values(ascending=False)
    rates.plot(kind="bar", ax=ax, color="#446")
    ax.set_ylabel("Churn rate"); ax.set_title("Churn rate by contract type")
    ax.set_xticklabels(rates.index, rotation=15); fig.tight_layout()
    fig.savefig(EDA_DIR / "churn_by_contract.png", dpi=120); plt.close(fig)

    # 5. Correlation heatmap for numerics
    fig, ax = plt.subplots(figsize=(5, 4))
    num_df = df[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]].copy()
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Numeric feature correlations"); fig.tight_layout()
    fig.savefig(EDA_DIR / "numeric_correlations.png", dpi=120); plt.close(fig)

    logger.info("EDA plots written to %s", EDA_DIR)


if __name__ == "__main__":
    main()
