import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(text):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.splitlines(True)
    }


cells = [
    md("""# How to Build a Flight Delay Prediction Model Using AI

With a background in transportation analytics at FedEx, I wanted to test whether AI could help predict whether a flight will arrive at least 15 minutes late. This notebook uses only information available before scheduled departure."""),
    code("""from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
sns.set_theme(style="whitegrid")"""),
    md("""## 1. Load and audit the BTS data

Cancelled and diverted flights do not have a normal arrival-delay label, so they are audited and excluded rather than silently imputed."""),
    code("""candidates = [Path("data/BTS_Flights.csv"), Path("../upload/BTS_Flights.csv")]
csv_path = next((p for p in candidates if p.exists()), None)
if csv_path is None:
    raise FileNotFoundError("Download the BTS file to data/BTS_Flights.csv")

df = pd.read_csv(csv_path)
df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])
print(f"Rows: {len(df):,}")
print(f"Dates: {df['FL_DATE'].min().date()} to {df['FL_DATE'].max().date()}")
print(f"Cancelled: {df['CANCELLED'].sum():,}")
print(f"Diverted: {df['DIVERTED'].sum():,}")
print(f"Missing target: {df['ARR_DEL15'].isna().sum():,}")"""),
    code("""model_df = df.loc[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].copy()
model_df = model_df.dropna(subset=["ARR_DEL15", "CRS_ELAPSED_TIME"])
model_df["ARR_DEL15"] = model_df["ARR_DEL15"].astype(int)
model_df["DAY_OF_MONTH"] = model_df["FL_DATE"].dt.day
model_df["DEP_HOUR"] = (model_df["CRS_DEP_TIME"] // 100) % 24
model_df["DEP_MINUTE"] = model_df["CRS_DEP_TIME"] % 100
model_df["ARR_HOUR"] = (model_df["CRS_ARR_TIME"] // 100) % 24
model_df["ARR_MINUTE"] = model_df["CRS_ARR_TIME"] % 100
print(f"Modeling rows: {len(model_df):,}")
print(f"Delayed: {model_df['ARR_DEL15'].mean():.1%}")"""),
    md("""![Daily delay rate](results/daily_delay_rate.png)

## 2. Use a chronological holdout

Training uses June 1–23. The untouched test set uses June 24–30, so the evaluation better resembles predicting future flights."""),
    code("""categorical = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
numeric = ["DAY_OF_WEEK", "DAY_OF_MONTH", "DEP_HOUR", "DEP_MINUTE",
           "ARR_HOUR", "ARR_MINUTE", "CRS_ELAPSED_TIME", "DISTANCE"]
features = categorical + numeric
cutoff = pd.Timestamp("2026-06-24")
train = model_df.loc[model_df["FL_DATE"] < cutoff]
test = model_df.loc[model_df["FL_DATE"] >= cutoff]
X_train, y_train = train[features], train["ARR_DEL15"]
X_test, y_test = test[features], test["ARR_DEL15"]
print(f"Train: {len(train):,}; test: {len(test):,}")"""),
    md("""## 3. Compare a dummy baseline, logistic regression and Random Forest

The baseline exposes the accuracy trap. One-hot encoding is fit inside each pipeline, preventing preprocessing leakage."""),
    code("""preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
    ("num", StandardScaler(), numeric),
])
models = {
    "Dummy baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": Pipeline([
        ("prep", preprocess),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Random Forest": Pipeline([
        ("prep", preprocess),
        ("model", RandomForestClassifier(
            n_estimators=120, max_depth=18, min_samples_leaf=8,
            max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE)),
    ]),
}
rows, predictions = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    probability = model.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.5).astype(int)
    predictions[name] = prediction
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probability),
        "pr_auc": average_precision_score(y_test, probability),
    })
results = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
results.style.format({c: "{:.3f}" for c in results.columns if c != "model"})"""),
    md("""## 4. Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 60.0% | 32.5% | 74.3% | 45.2% | 71.0% | 41.0% |
| Logistic regression | 49.6% | 28.4% | 83.8% | 42.5% | 69.4% | 38.4% |
| Predict-all-on-time baseline | 77.8% | 0.0% | 0.0% | 0.0% | 50.0% | 22.2% |

The apparently accurate baseline catches no delays. The Random Forest catches 74.3% of delayed flights, but only 32.5% of its warnings are correct. That trade-off matters more than a single accuracy number.

![Model comparison](results/model_comparison.png)

![Confusion matrix](results/confusion_matrix.png)"""),
    md("""## 5. What the model used

Scheduled departure and arrival hour were the strongest feature groups, followed by carrier and airport. Importance is predictive—not causal.

![Feature importance](results/feature_importance.png)"""),
    md("""## What AI did—and what required judgment

AI accelerated code drafting, metric explanations and plotting. Human judgment defined the prediction point, excluded post-departure leakage, chose a chronological split and interpreted the false-warning trade-off.

### Next steps

- Add weather and congestion data available before departure.
- Tune the alert threshold against a defined warning budget.
- Validate across multiple seasons.
- Test calibration and drift."""),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
Path("flight_delay_prediction.ipynb").write_text(json.dumps(notebook, indent=1))
