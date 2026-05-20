# Customer Churn Prediction

End-to-end machine-learning pipeline that predicts which telecom customers are
likely to cancel their service, using the publicly available **IBM Telco
Customer Churn** dataset (~7,000 customers, 21 features).

The project is structured as a small Python package so each stage (data
loading, feature engineering, training, evaluation, inference) lives in its
own module, can be tested in isolation, and can be re-used in notebooks or a
serving environment.

## Results

| Model         | CV ROC-AUC      | Test ROC-AUC | Test PR-AUC | Test F1 |
|---------------|-----------------|--------------|-------------|---------|
| Logistic Reg. | _filled by run_ | _run_        | _run_       | _run_   |
| Random Forest | _filled by run_ | _run_        | _run_       | _run_   |
| XGBoost       | _filled by run_ | _run_        | _run_       | _run_   |

Exact numbers depend on the random seed and dataset version. The trained run
writes the real values into `reports/metrics.json` and the plots below into
`reports/figures/`:

- `roc_curves.png` - ROC curve for every model
- `pr_curves.png` - precision-recall curves
- `confusion_matrix.png` - confusion matrix for the best model
- `feature_importance.png` - top features driving churn
- `eda/` - exploratory plots produced by `notebooks/01_eda.py`

## Methodology

1. **EDA** (`notebooks/01_eda.py`) - class balance, tenure / charge
   distributions split by churn, churn rate by contract type, numeric
   correlations.
2. **Cleaning** (`src/preprocess.py`) - coerce the messy `TotalCharges`
   blanks to floats, map the target to {0, 1}, drop `customerID`.
3. **Feature engineering** (`src/features.py`) - implemented as an sklearn
   `TransformerMixin` so it sits inside the pipeline and is serialized with
   the model. Adds:
   - `TenureBucket` (0-12m / 12-24m / 24-48m / 48m+)
   - `NumServices` - count of add-on services subscribed (0-8)
   - `AvgChargePerMonth` - lifetime spend / tenure (proxy for plan size)
   - `ChargeRatio` - current monthly charge / historical average (proxy for
     a recent price hike)
4. **Preprocessing** (`src/preprocess.py`) - one `ColumnTransformer`:
   median-impute + standard-scale numerics, most-frequent-impute + one-hot
   encode categoricals.
5. **Modeling** (`src/models.py`, `src/train.py`) - three baselines wrapped
   inside one sklearn `Pipeline` each, so the preprocessing fits inside the
   cross-validation loop and there's no train/test leakage:
   - Logistic Regression with `class_weight="balanced"`
   - Random Forest with `class_weight="balanced"`
   - XGBoost with `scale_pos_weight` set from the train-set class ratio
6. **Validation** - stratified 5-fold cross-validation on the training split,
   scored by ROC-AUC. Best model selected by held-out test ROC-AUC.
7. **Evaluation** (`src/evaluate.py`) - test ROC-AUC, PR-AUC, F1, confusion
   matrix, classification report, and feature-importance plot (uses
   `feature_importances_` for tree models, `|coef|` for logistic regression).
8. **Inference** (`src/predict.py`) - CLI that loads the best saved pipeline
   and scores new customers from a CSV.

## Project structure

```
churn-prediction/
|-- main.py                  # End-to-end entrypoint
|-- requirements.txt
|-- README.md
|-- src/
|   |-- config.py            # Paths, schema, hyperparameters
|   |-- data_loader.py       # Download + synthetic fallback
|   |-- preprocess.py        # Cleaning + ColumnTransformer
|   |-- features.py          # ChurnFeatureEngineer (sklearn transformer)
|   |-- models.py            # Model registry
|   |-- train.py             # CV training + model persistence
|   |-- evaluate.py          # Test metrics + plots
|   |-- predict.py           # Batch inference CLI
|-- notebooks/
|   |-- 01_eda.py            # Exploratory plots
|-- tests/
|   |-- test_pipeline.py     # Smoke tests for the pipeline
|-- data/                    # Dataset cache (gitignored)
|-- models/                  # Fitted pipelines (gitignored)
|-- reports/
|   |-- figures/             # Plots
|   |-- metrics.json         # Final test metrics
|   |-- cv_summary.json      # Per-fold CV scores
```

## Quick start

```bash
# 1. Clone and install
git clone <your-repo-url> churn-prediction && cd churn-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full pipeline (downloads data, trains, evaluates, saves plots)
python main.py

# 3. (Optional) Inspect the data with EDA plots
python -m notebooks.01_eda

# 4. Score new customers
python -m src.predict path/to/new_customers.csv --output predictions.csv

# 5. Run smoke tests
pytest -q
```

`main.py` is idempotent - the dataset is cached in `data/` and re-running the
pipeline just re-trains and overwrites the artifacts.

## Design choices worth calling out

- **Pipelines everywhere.** Cleaning is done once outside the pipeline (because
  it changes the schema), but every feature transformation that depends on
  fitted state (imputation values, scaler statistics, one-hot vocabularies) is
  inside an sklearn `Pipeline`. This is the cheapest way to make sure the
  cross-validation score is honest and that the saved `.joblib` file contains
  everything inference needs.
- **Class imbalance.** Roughly 26.5% of customers churn. Three different
  remedies are used (`class_weight="balanced"` for logistic regression and
  random forest, `scale_pos_weight` for XGBoost), and the validation metric
  is ROC-AUC so a small class doesn't dominate the score.
- **Tested.** `tests/test_pipeline.py` asserts the cleaning contract, the
  feature-engineer contract, and that a small pipeline can fit end-to-end.
  Run with `pytest -q`.
- **Reproducible.** Every random source is seeded from
  `src.config.RANDOM_STATE`.
- **Offline fallback.** If the dataset URL is unreachable, `data_loader.py`
  writes a small synthetic dataset with the same schema so the rest of the
  pipeline still runs.

## What I'd add next

- Probability calibration (Platt / isotonic) so the predicted scores can be
  turned into expected-value calculations.
- A SHAP summary plot for individual-level explanations.
- A small FastAPI wrapper around `predict.py` so the model can be served as
  an HTTP endpoint.
- An MLflow tracking server to log every CV run.

## Dataset

IBM Telco Customer Churn - publicly mirrored at
https://github.com/IBM/telco-customer-churn-on-icp4d. ~7,043 rows, 21 columns,
binary target `Churn` (Yes/No).
