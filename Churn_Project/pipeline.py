# -*- coding: utf-8 -*-
"""
pipeline.py -- End-to-end Customer Churn ML Pipeline
======================================================
Steps:
  1. Load & clean data
  2. EDA  -> 3 saved visualisations
  3. Statistical analysis (T-test + Bootstrap CI)
  4. Train/Test split + sklearn Pipeline (preprocessor + classifier)
  5. GridSearchCV hyperparameter tuning for Logistic Regression & KNN
  6. Evaluation (Accuracy, Precision, Recall, F1, Confusion Matrix)
  7. Export best pipeline as model.pkl
"""

import os
import warnings
import json
import sys

# Force UTF-8 output so special chars never cause encoding errors
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import scipy.stats as stats

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

# --- Paths ---
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, "data.csv")
MODEL_PATH  = os.path.join(BASE_DIR, "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

print("=" * 65)
print("  CUSTOMER CHURN PREDICTION PIPELINE")
print("=" * 65)

# ===========================================================================
# 1. LOAD & CLEAN DATA
# ===========================================================================
print("\n[STEP 1] Loading and cleaning data ...")

df = pd.read_csv(DATA_PATH)
print(f"  Raw shape: {df.shape}")

# Drop uninformative ID columns
id_cols = [c for c in df.columns if "id" in c.lower() or "customer" in c.lower()]
df.drop(columns=id_cols, errors="ignore", inplace=True)

# Normalise column names (handle lowercase aliases from IBM dataset)
col_alias = {
    "tenure":          "Tenure",
    "monthlycharges":  "MonthlyCharges",
    "totalcharges":    "TotalCharges",
    "contract":        "Contract",
    "internetservice": "InternetService",
    "churn":           "Churn",
}
df.rename(
    columns={c: col_alias[c.lower()] for c in df.columns if c.lower() in col_alias},
    inplace=True,
)

# TotalCharges: coerce to numeric (IBM dataset uses blank strings for new subscribers)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Identify feature column types (before target separation)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols     = df.select_dtypes(include="object").columns.tolist()
for lst in (numeric_cols, cat_cols):
    if "Churn" in lst:
        lst.remove("Churn")

missing_before = int(df.isnull().sum().sum())

# Missing value imputation
for col in numeric_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)
for col in cat_cols:
    if df[col].isnull().any():
        df[col].fillna(df[col].mode()[0], inplace=True)

missing_after = int(df.isnull().sum().sum())
print(f"  Missing values before: {missing_before}, after: {missing_after}")
print(f"  Cleaned shape: {df.shape}")

# Encode target
le = LabelEncoder()
df["Churn"] = le.fit_transform(df["Churn"].astype(str))
pos_label = int(le.transform(["Yes"])[0]) if "Yes" in le.classes_ else 1
print(f"  Churn classes: {dict(enumerate(le.classes_))} | positive label = {pos_label}")

X = df.drop(columns=["Churn"])
y = df["Churn"]

numeric_features  = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features      = X.select_dtypes(include="object").columns.tolist()
print(f"  Numeric features ({len(numeric_features)}): {numeric_features}")
print(f"  Categorical features ({len(cat_features)}): {cat_features}")

# ===========================================================================
# 2. EDA -- THREE VISUALISATIONS
# ===========================================================================
print("\n[STEP 2] Generating EDA visualisations ...")

# Plot 1: Correlation Heatmap
fig, ax = plt.subplots(figsize=(10, 7))
corr_df = df[numeric_features + ["Churn"]].corr()
mask = np.triu(np.ones_like(corr_df, dtype=bool))
sns.heatmap(
    corr_df, mask=mask, annot=True, fmt=".2f",
    cmap="coolwarm", linewidths=0.5, ax=ax,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Correlation Heatmap -- Numeric Features vs Churn", fontsize=14, fontweight="bold")
plt.tight_layout()
path1 = os.path.join(BASE_DIR, "eda_correlation_heatmap.png")
fig.savefig(path1, dpi=150)
plt.close(fig)
print(f"  Saved: {path1}")

# Plot 2: Box-plots -- MonthlyCharges & Tenure by Churn
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
churn_labels = {i: cls for i, cls in enumerate(le.classes_)}
df_plot = df.copy()
df_plot["Churn_Label"] = df_plot["Churn"].map(churn_labels)

# Use matplotlib directly to avoid seaborn 0.13.2 palette/boxprops bug
no_churn  = df_plot[df_plot["Churn_Label"] == "No"]["MonthlyCharges"]
yes_churn = df_plot[df_plot["Churn_Label"] == "Yes"]["MonthlyCharges"]
bp0 = axes[0].boxplot([no_churn, yes_churn], patch_artist=True,
                       labels=["No", "Yes"])
bp0["boxes"][0].set_facecolor("#4CAF50")
bp0["boxes"][1].set_facecolor("#F44336")
axes[0].set_title("Monthly Charges by Churn Status", fontweight="bold")
axes[0].set_xlabel("Churn")
axes[0].set_ylabel("Monthly Charges ($)")

no_tenure  = df_plot[df_plot["Churn_Label"] == "No"]["Tenure"]
yes_tenure = df_plot[df_plot["Churn_Label"] == "Yes"]["Tenure"]
bp1 = axes[1].boxplot([no_tenure, yes_tenure], patch_artist=True,
                       labels=["No", "Yes"])
bp1["boxes"][0].set_facecolor("#2196F3")
bp1["boxes"][1].set_facecolor("#FF9800")

plt.suptitle("Key Feature Distributions by Churn Status", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
path2 = os.path.join(BASE_DIR, "eda_boxplots_churn.png")
fig.savefig(path2, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {path2}")

# Plot 3: Stacked Bar -- Contract Type & Internet Service vs Churn Rate
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Compute counts and percentages; ensure columns are strings
contract_counts = df_plot.groupby(["Contract", "Churn_Label"]).size().unstack(fill_value=0)
contract_counts.columns = [str(c) for c in contract_counts.columns]
contract_pct = contract_counts.div(contract_counts.sum(axis=1), axis=0).mul(100)
contract_pct.plot(kind="bar", stacked=True, colormap="RdYlGn_r", ax=axes[0], rot=20)
axes[0].set_title("Contract Type vs Churn Rate (%)", fontweight="bold")
axes[0].set_xlabel("Contract Type")
axes[0].set_ylabel("Percentage (%)")
axes[0].legend(title="Churn", loc="lower right")
axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

if "InternetService" in df_plot.columns:
    internet_counts = (
        df_plot.groupby(["InternetService", "Churn_Label"]).size().unstack(fill_value=0)
    )
    internet_counts.columns = [str(c) for c in internet_counts.columns]
    internet_pct = internet_counts.div(internet_counts.sum(axis=1), axis=0).mul(100)
    internet_pct.plot(kind="bar", stacked=True, colormap="Blues_r", ax=axes[1], rot=20)
    axes[1].set_title("Internet Service vs Churn Rate (%)", fontweight="bold")
    axes[1].set_xlabel("Internet Service Type")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend(title="Churn", loc="lower right")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

plt.suptitle("Categorical Feature Analysis vs Churn", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
path3 = os.path.join(BASE_DIR, "eda_categorical_churn.png")
fig.savefig(path3, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"  Saved: {path3}")

# ===========================================================================
# 3. STATISTICAL ANALYSIS
# ===========================================================================
print("\n[STEP 3] Statistical analysis ...")

churned     = df.loc[df["Churn"] == pos_label, "MonthlyCharges"]
not_churned = df.loc[df["Churn"] != pos_label, "MonthlyCharges"]

# Welch's T-test (unequal variances)
t_stat, p_value = stats.ttest_ind(churned, not_churned, equal_var=False)
print(f"  Welch T-test on MonthlyCharges:")
print(f"    t-statistic = {t_stat:.4f}  |  p-value = {p_value:.6f}")
significance = "Statistically significant difference (p < 0.05)" if p_value < 0.05 \
               else "No statistically significant difference (p >= 0.05)"
print(f"    -> {significance}")

# Bootstrap 95% CI for mean MonthlyCharges of churned customers
n_bootstrap = 2000
rng_bs = np.random.default_rng(123)
bs_means = [
    rng_bs.choice(churned, size=len(churned), replace=True).mean()
    for _ in range(n_bootstrap)
]
ci_low, ci_high = np.percentile(bs_means, [2.5, 97.5])
print(f"\n  Bootstrap 95% CI for mean MonthlyCharges (churned):")
print(f"    [{ci_low:.2f}, {ci_high:.2f}]  (observed mean = {churned.mean():.2f})")

stats_results = {
    "t_stat":                     round(float(t_stat), 4),
    "p_value":                    round(float(p_value), 6),
    "bs_ci_low":                  round(float(ci_low), 2),
    "bs_ci_high":                 round(float(ci_high), 2),
    "churned_mean_monthly":       round(float(churned.mean()), 2),
    "not_churned_mean_monthly":   round(float(not_churned.mean()), 2),
}

# ===========================================================================
# 4. TRAIN / TEST SPLIT + PREPROCESSOR
# ===========================================================================
print("\n[STEP 4] Train/Test split & preprocessing pipeline ...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"  Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"  Churn rate  train={y_train.mean():.2%}  test={y_test.mean():.2%}")

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot",  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer,  numeric_features),
    ("cat", categorical_transformer, cat_features),
])
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ===========================================================================
# 5. MODEL TRAINING & HYPERPARAMETER TUNING
# ===========================================================================
print("\n[STEP 5] GridSearchCV hyperparameter tuning ...")

# --- Model A: Logistic Regression ---
lr_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier",   LogisticRegression(max_iter=1000, random_state=42,
                                         class_weight="balanced")),
])
lr_param_grid = {
    "classifier__C":       [0.01, 0.1, 1, 10],
    "classifier__solver":  ["lbfgs", "saga"],
    "classifier__penalty": ["l2"],
}
lr_gs = GridSearchCV(
    lr_pipeline, lr_param_grid, cv=cv_strategy,
    scoring="f1", n_jobs=-1, verbose=0
)
lr_gs.fit(X_train, y_train)
print(f"  LR  best params : {lr_gs.best_params_}")
print(f"  LR  best CV F1  : {lr_gs.best_score_:.4f}")

# --- Model B: K-Nearest Neighbours ---
knn_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier",   KNeighborsClassifier()),
])
knn_param_grid = {
    "classifier__n_neighbors": [3, 5, 7, 11, 15],
    "classifier__weights":     ["uniform", "distance"],
    "classifier__metric":      ["euclidean", "manhattan"],
}
knn_gs = GridSearchCV(
    knn_pipeline, knn_param_grid, cv=cv_strategy,
    scoring="f1", n_jobs=-1, verbose=0
)
knn_gs.fit(X_train, y_train)
print(f"  KNN best params : {knn_gs.best_params_}")
print(f"  KNN best CV F1  : {knn_gs.best_score_:.4f}")

# ===========================================================================
# 6. EVALUATION
# ===========================================================================
print("\n[STEP 6] Evaluating on hold-out test set ...")

def evaluate(name: str, gs_result: GridSearchCV) -> dict:
    best   = gs_result.best_estimator_
    y_pred = best.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    rec  = recall_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    f1   = f1_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)
    print(f"\n  -- {name} --")
    print(f"    Accuracy  : {acc:.4f}")
    print(f"    Precision : {prec:.4f}")
    print(f"    Recall    : {rec:.4f}")
    print(f"    F1-score  : {f1:.4f}")
    print(f"    Confusion Matrix:\n{cm}")
    print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))
    return {
        "accuracy":  round(acc, 4),
        "precision": round(prec, 4),
        "recall":    round(rec, 4),
        "f1":        round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "best_cv_f1":  round(float(gs_result.best_score_), 4),
        "best_params": str(gs_result.best_params_),
    }

lr_metrics  = evaluate("Logistic Regression", lr_gs)
knn_metrics = evaluate("KNN", knn_gs)

# ===========================================================================
# 7. SELECT BEST MODEL & EXPORT
# ===========================================================================
print("\n[STEP 7] Selecting best model and exporting ...")

if lr_metrics["f1"] >= knn_metrics["f1"]:
    best_model   = lr_gs.best_estimator_
    best_name    = "Logistic Regression"
    best_metrics = lr_metrics
else:
    best_model   = knn_gs.best_estimator_
    best_name    = "KNN"
    best_metrics = knn_metrics

print(f"  Best model: {best_name}  (F1 = {best_metrics['f1']:.4f})")

joblib.dump(best_model, MODEL_PATH)
print(f"  Saved: {MODEL_PATH}")

# Confusion Matrix plot for best model
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(
    confusion_matrix=np.array(best_metrics["confusion_matrix"]),
    display_labels=le.classes_,
).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix -- {best_name}", fontweight="bold")
plt.tight_layout()
cm_path = os.path.join(BASE_DIR, "confusion_matrix_best_model.png")
fig.savefig(cm_path, dpi=150)
plt.close(fig)
print(f"  Saved: {cm_path}")

# Persist metrics JSON for documentation script
metrics_payload = {
    "dataset_shape":   list(df.shape),
    "missing_before":  missing_before,
    "missing_after":   missing_after,
    "train_size":      int(X_train.shape[0]),
    "test_size":       int(X_test.shape[0]),
    "churn_rate_pct":  round(float(y.mean()) * 100, 2),
    "stats":           stats_results,
    "logistic_regression": lr_metrics,
    "knn":             knn_metrics,
    "best_model":      best_name,
    "best_metrics":    best_metrics,
    "numeric_features": numeric_features,
    "cat_features":    cat_features,
}
with open(METRICS_PATH, "w", encoding="utf-8") as fh:
    json.dump(metrics_payload, fh, indent=2)
print(f"  Saved: {METRICS_PATH}")

print("\n" + "=" * 65)
print("  PIPELINE COMPLETE -- ALL FILES GENERATED SUCCESSFULLY")
print("=" * 65)
