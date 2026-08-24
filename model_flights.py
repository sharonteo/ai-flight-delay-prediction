from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SOURCE = Path("data/BTS_Flights.csv")
OUT = Path("results")
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def hhmm_hour(value):
    return (value // 100) % 24


def hhmm_minute(value):
    return value % 100


df = pd.read_csv(SOURCE)
df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])

audit = {
    "raw_rows": int(len(df)),
    "date_min": str(df["FL_DATE"].min().date()),
    "date_max": str(df["FL_DATE"].max().date()),
    "cancelled": int(df["CANCELLED"].sum()),
    "diverted": int(df["DIVERTED"].sum()),
    "missing_target": int(df["ARR_DEL15"].isna().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
}

model_df = df.loc[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)].copy()
model_df = model_df.dropna(subset=["ARR_DEL15", "CRS_ELAPSED_TIME"])
model_df["ARR_DEL15"] = model_df["ARR_DEL15"].astype(int)
model_df["DAY_OF_MONTH"] = model_df["FL_DATE"].dt.day
model_df["DEP_HOUR"] = hhmm_hour(model_df["CRS_DEP_TIME"])
model_df["DEP_MINUTE"] = hhmm_minute(model_df["CRS_DEP_TIME"])
model_df["ARR_HOUR"] = hhmm_hour(model_df["CRS_ARR_TIME"])
model_df["ARR_MINUTE"] = hhmm_minute(model_df["CRS_ARR_TIME"])

categorical = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
numeric = [
    "DAY_OF_WEEK", "DAY_OF_MONTH", "DEP_HOUR", "DEP_MINUTE",
    "ARR_HOUR", "ARR_MINUTE", "CRS_ELAPSED_TIME", "DISTANCE",
]
features = categorical + numeric

# A forward-looking holdout: train on June 1-23, test on June 24-30.
cutoff = pd.Timestamp("2026-06-24")
train = model_df.loc[model_df["FL_DATE"] < cutoff]
test = model_df.loc[model_df["FL_DATE"] >= cutoff]
X_train, y_train = train[features], train["ARR_DEL15"]
X_test, y_test = test[features], test["ARR_DEL15"]

preprocess = ColumnTransformer(
    [
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
        ("num", StandardScaler(), numeric),
    ]
)

models = {
    "Dummy baseline": DummyClassifier(strategy="prior"),
    "Logistic regression": Pipeline(
        [
            ("prep", preprocess),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    ),
    "Random Forest": Pipeline(
        [
            ("prep", preprocess),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=120,
                    max_depth=18,
                    min_samples_leaf=8,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    ),
}

metrics = []
predictions = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    predictions[name] = {"prob": prob, "pred": pred}
    metrics.append(
        {
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
            "pr_auc": average_precision_score(y_test, prob),
        }
    )

metrics_df = pd.DataFrame(metrics).sort_values("pr_auc", ascending=False)
metrics_df.to_csv(OUT / "model_metrics.csv", index=False)

best_name = metrics_df.iloc[0]["model"]
best_pred = predictions[best_name]["pred"]
cm = confusion_matrix(y_test, best_pred)

# Aggregate one-hot feature importance back to the original input fields.
rf_pipeline = models["Random Forest"]
feature_names = rf_pipeline.named_steps["prep"].get_feature_names_out()
feature_importance = pd.DataFrame(
    {
        "encoded_feature": feature_names,
        "importance": rf_pipeline.named_steps["model"].feature_importances_,
    }
)

def original_feature(name):
    clean = name.split("__", 1)[-1]
    for col in categorical + numeric:
        if clean == col or clean.startswith(f"{col}_"):
            return col
    return clean

feature_importance["feature"] = feature_importance["encoded_feature"].map(original_feature)
grouped_importance = (
    feature_importance.groupby("feature", as_index=False)["importance"]
    .sum().sort_values("importance", ascending=False)
)
grouped_importance.to_csv(OUT / "feature_importance.csv", index=False)

audit.update(
    {
        "model_rows": int(len(model_df)),
        "overall_delay_rate": float(model_df["ARR_DEL15"].mean()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_delay_rate": float(y_train.mean()),
        "test_delay_rate": float(y_test.mean()),
        "best_model": best_name,
        "best_confusion_matrix": cm.tolist(),
    }
)
(OUT / "audit.json").write_text(json.dumps(audit, indent=2))

sns.set_theme(style="whitegrid")
colors = ["#35D6ED", "#FFB547", "#38D996"]
plot_df = metrics_df.melt(
    id_vars="model", value_vars=["accuracy", "precision", "recall", "f1", "pr_auc"],
    var_name="metric", value_name="score"
)
fig, ax = plt.subplots(figsize=(11, 6))
sns.barplot(data=plot_df, x="metric", y="score", hue="model", palette=colors, ax=ax)
ax.set(title="Flight-delay model performance on June 24-30, 2026", xlabel="", ylabel="Score", ylim=(0, 1))
ax.legend(title="")
fig.tight_layout()
fig.savefig(OUT / "model_comparison.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(
    cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
    xticklabels=["On time", "Delayed"], yticklabels=["On time", "Delayed"], ax=ax
)
ax.set(title=f"{best_name}: confusion matrix", xlabel="Predicted", ylabel="Actual")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 6))
sns.barplot(
    data=grouped_importance, x="importance", y="feature",
    color="#35D6ED", ax=ax
)
ax.set(title="Random Forest feature importance", xlabel="Share of total importance", ylabel="")
fig.tight_layout()
fig.savefig(OUT / "feature_importance.png", dpi=180)
plt.close(fig)

daily = model_df.groupby("FL_DATE", as_index=False)["ARR_DEL15"].agg(["mean", "size"]).reset_index()
fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(daily["FL_DATE"], daily["mean"], color="#FF5470", linewidth=2.5, marker="o", markersize=4)
ax.axhline(model_df["ARR_DEL15"].mean(), color="#35D6ED", linestyle="--", label="Monthly average")
ax.set(title="Daily share of completed flights arriving 15+ minutes late", xlabel="", ylabel="Delay rate")
ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
ax.legend()
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(OUT / "daily_delay_rate.png", dpi=180)
plt.close(fig)

print(json.dumps(audit, indent=2))
print(metrics_df.to_string(index=False))
