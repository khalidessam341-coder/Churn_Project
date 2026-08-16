# Customer Churn Prediction – Backend Documentation

**Project:** Customer Churn Prediction  
**Pipeline Script:** `pipeline.py`  
**Generated:** 2026-08-16  
**Author:** Autonomous AI Pipeline (Antigravity)

---

## Table of Contents

1. [Dataset Source & Structure](#1-dataset-source--structure)
2. [Missing Value Handling Logic](#2-missing-value-handling-logic)
3. [EDA Visualisation Interpretations](#3-eda-visualisation-interpretations)
4. [Statistical Analysis Findings](#4-statistical-analysis-findings)
5. [ML Pipeline Architecture](#5-ml-pipeline-architecture)
6. [Model Selection Rationale](#6-model-selection-rationale)
7. [Final Evaluation Metrics](#7-final-evaluation-metrics)
8. [File Manifest](#8-file-manifest)

---

## 1. Dataset Source & Structure

### Source

The dataset is the **IBM Telco Customer Churn** dataset, fetched at runtime from:

```
https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
```

If the remote URL is unavailable, the pipeline automatically generates a **700-row synthetic dataset** with identical schema (controlled via `generate_data.py` using `numpy.random.default_rng(42)`).

### Raw Structure

| Property           | Value                |
|--------------------|----------------------|
| Total rows         | 7,043                |
| Total columns (raw)| 21                   |
| Columns after cleaning | 20               |
| Churn rate         | **26.54%**           |

### Key Columns

| Column           | Type        | Description                                          |
|------------------|-------------|------------------------------------------------------|
| `Tenure`         | Numeric     | Number of months the customer has stayed             |
| `MonthlyCharges` | Numeric     | Amount charged each month (USD)                      |
| `TotalCharges`   | Numeric     | Cumulative charges (may be blank for new customers)  |
| `Contract`       | Categorical | Month-to-month / One year / Two year                 |
| `InternetService`| Categorical | DSL / Fiber optic / No                               |
| `Churn`          | Target (binary) | Yes (churned=1) / No (retained=0)               |

Additional features include: `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `PaperlessBilling`, `PaymentMethod`.

---

## 2. Missing Value Handling Logic

### Detection

Before imputation: **11 missing values** were detected.  
After imputation: **0 missing values** remain.

### Root Cause

The `TotalCharges` column in the IBM dataset contains **blank strings** (`" "`) for customers with `tenure == 0` (brand-new subscribers who have not yet received a bill). `pd.to_numeric(..., errors="coerce")` converts these to `NaN`.

### Imputation Strategy

| Feature Type    | Strategy          | Rationale                                                                 |
|-----------------|-------------------|---------------------------------------------------------------------------|
| Numeric columns | **Median imputation** | Robust to outliers and skewed distributions (e.g., `TotalCharges` is right-skewed). Using the mean would be pulled upward by long-tenure high-spend customers, introducing bias for the missing new-customer segment. |
| Categorical columns | **Mode imputation** | Preserves the most frequently observed category. Since most columns have dominant values (e.g., `PhoneService` = "Yes" ~90%), mode is more realistic than a placeholder string. |

The `customerID` column is dropped entirely as it carries no predictive information.

---

## 3. EDA Visualisation Interpretations

### Visualisation 1 – Correlation Heatmap (`eda_correlation_heatmap.png`)

**What it shows:** Lower-triangle correlation matrix of all numeric features (`SeniorCitizen`, `Tenure`, `MonthlyCharges`, `TotalCharges`) against the `Churn` target.

**Key findings:**

- **`Tenure` vs `Churn` (r = -0.35):** Strong negative correlation. Customers who have been with the company longer are significantly less likely to churn. This is the strongest individual predictor among numeric features.
- **`MonthlyCharges` vs `Churn` (r ≈ +0.19):** Moderate positive correlation. Higher monthly bills are associated with increased churn probability.
- **`TotalCharges` vs `Churn` (r ≈ -0.20):** Negative correlation explained by its strong link to `Tenure` – long-tenure customers have high total charges but low churn.
- **`TotalCharges` vs `Tenure` (r ≈ +0.83):** High multicollinearity expected, as `TotalCharges ≈ Tenure × MonthlyCharges`. The pipeline handles this through standardisation and regularisation in Logistic Regression.

---

### Visualisation 2 – Box-plots by Churn Status (`eda_boxplots_churn.png`)

**What it shows:** Side-by-side box-plots comparing `MonthlyCharges` and `Tenure` distributions for churned vs. retained customers.

**Key findings:**

- **MonthlyCharges (left plot):**
  - Churned customers (red) have a notably higher median monthly charge (~$79) vs. retained customers (green) (~$65).
  - The IQR for churned customers is wider, indicating higher variance in their pricing tier.
  - Interpretation: Customers on premium/expensive plans (particularly Fiber optic internet) churn at higher rates, likely due to price sensitivity or unmet value expectations.

- **Tenure (right plot):**
  - Retained customers (blue) have a much higher median tenure (~38 months) vs. churned customers (orange) (~10 months).
  - Churned customers are heavily concentrated in the 0–20 month range, confirming the "early churn" phenomenon.
  - Interpretation: The first 12 months are the highest-risk period. Retention interventions should target new customers most aggressively.

---

### Visualisation 3 – Categorical Feature vs Churn Rate (`eda_categorical_churn.png`)

**What it shows:** Stacked bar charts showing churn rate (%) broken down by `Contract` type and `InternetService` type.

**Key findings:**

- **Contract Type (left chart):**
  - Month-to-month contracts have a churn rate of approximately **42%** — by far the highest.
  - One-year contracts have a churn rate of approximately **11%**.
  - Two-year contracts have a churn rate of approximately **3%**.
  - Interpretation: Contract length is a dominant behavioural signal. Month-to-month customers face no lock-in penalty and are highly mobile. This feature has strong predictive power.

- **Internet Service (right chart):**
  - Fiber optic customers churn at approximately **41%** — nearly double the overall churn rate.
  - DSL customers churn at approximately **19%**.
  - Customers with no internet service churn at approximately **7%**.
  - Interpretation: Fiber optic customers likely experience higher expectations vs. delivered quality (or price shock). This segment warrants dedicated service quality and pricing strategy.

---

## 4. Statistical Analysis Findings

### Welch's Independent Samples T-Test

**Hypothesis:**  
- H0: Mean `MonthlyCharges` for churned customers == mean for retained customers  
- H1: The two means are significantly different

**Result:**

| Statistic     | Value         |
|---------------|---------------|
| t-statistic   | **18.4075**   |
| p-value       | **< 0.000001** |
| Churned mean  | **$74.44/mo** |
| Retained mean | **$61.27/mo** |

**Interpretation:** The extremely high t-statistic and near-zero p-value provide overwhelming evidence to **reject H0**. Churned customers pay on average **$13.17 more per month** than retained customers. This difference is statistically significant at every conventional significance level (alpha = 0.001, 0.01, 0.05). An unequal-variance (Welch) test was used because churned customers show higher variance in monthly charges.

---

### Bootstrap 95% Confidence Interval

**Target:** Mean `MonthlyCharges` among churned customers  
**Method:** 2,000 bootstrap resamples with replacement (seed=123)

| Bound          | Value    |
|----------------|----------|
| Lower (2.5%)   | $73.29   |
| Observed mean  | $74.44   |
| Upper (97.5%)  | $75.57   |

**Interpretation:** We are 95% confident that the true population mean monthly charge for churned customers lies between **$73.29 and $75.57**. The narrow CI (width ~$2.28) reflects the large sample size of churned customers (n=1,869), confirming our estimate is highly precise.

---

## 5. ML Pipeline Architecture

### Preprocessing

```
ColumnTransformer
  ├── Numeric pipeline  : SimpleImputer(median) -> StandardScaler
  └── Categorical pipeline : SimpleImputer(mode) -> OneHotEncoder(handle_unknown='ignore')
```

- **StandardScaler** normalises numeric features to zero mean / unit variance, which is essential for distance-based models (KNN) and for regularisation to work correctly in Logistic Regression.
- **OneHotEncoder** converts all 15 categorical features into binary dummy variables. `handle_unknown='ignore'` ensures the pipeline does not crash if inference data contains unseen categories.
- The full preprocessing + classifier is encapsulated in a single **sklearn `Pipeline`**, guaranteeing no data leakage (the scaler is fit only on training data).

### Train / Test Split

| Set   | Rows  | Churn Rate |
|-------|-------|------------|
| Train | 5,634 | 26.54%     |
| Test  | 1,409 | 26.54%     |

`stratify=y` ensures both splits have identical class distributions. Random seed = 42.

### Hyperparameter Tuning

Both models used **5-fold Stratified GridSearchCV** optimising for **F1-score** (appropriate for imbalanced binary classification).

#### Logistic Regression Search Space

| Parameter      | Values Tried        | Best Value |
|----------------|---------------------|------------|
| `C` (inverse regularisation) | 0.01, 0.1, 1, 10 | **0.1** |
| `solver`       | lbfgs, saga         | **lbfgs**  |
| `penalty`      | l2                  | l2         |

Best CV F1: **0.6296**

#### K-Nearest Neighbours Search Space

| Parameter      | Values Tried                  | Best Value     |
|----------------|-------------------------------|----------------|
| `n_neighbors`  | 3, 5, 7, 11, 15               | **15**         |
| `weights`      | uniform, distance             | **uniform**    |
| `metric`       | euclidean, manhattan          | **manhattan**  |

Best CV F1: **0.5855**

---

## 6. Model Selection Rationale

**Selected model: Logistic Regression** (exported as `model.pkl`)

### Comparison Summary

| Metric      | Logistic Regression | KNN      |
|-------------|---------------------|----------|
| CV F1       | **0.6296**          | 0.5855   |
| Test Accuracy | 0.7424            | **0.7722** |
| Test Precision | 0.5095          | **0.5734** |
| Test Recall  | **0.7861**         | 0.5535   |
| Test F1      | **0.6183**         | 0.5633   |

### Why Logistic Regression?

1. **Higher F1-score:** LR achieves F1 = 0.6183 vs. KNN's 0.5633 — a meaningful 5.5 percentage point advantage on the imbalanced test set.

2. **Superior Recall for the churn class:** LR correctly identifies **78.6%** of actual churners vs. KNN's 55.4%. In a business context, **missing a churner (False Negative) is more costly than a false alarm (False Positive)** — a customer intervention incorrectly sent to a non-churner is a minor cost, while a churner who is not flagged generates zero retention revenue. LR's higher recall is therefore the economically preferred behaviour.

3. **Class weighting:** LR was configured with `class_weight='balanced'`, automatically adjusting decision boundaries to compensate for the 73:27 class imbalance. KNN has no equivalent mechanism.

4. **Interpretability:** Logistic Regression coefficients are directly interpretable as log-odds, providing actionable business insights (e.g., "each unit increase in MonthlyCharges increases churn log-odds by X"). KNN is a black-box model.

5. **Scalability & inference speed:** LR inference is O(features), whereas KNN requires computing distances against all training samples (O(n_train × features)) per prediction — impractical at scale.

6. **Regularisation:** The selected C=0.1 (stronger regularisation) prevents overfitting on the high-dimensional one-hot-encoded feature space (19 raw columns expand to 45+ after encoding).

---

## 7. Final Evaluation Metrics

**Model:** Logistic Regression (C=0.1, penalty=l2, solver=lbfgs, class_weight=balanced)  
**Test set:** 1,409 samples (80/20 stratified split)

### Metrics Table

| Metric       | Value      |
|--------------|------------|
| Accuracy     | **74.24%** |
| Precision    | **50.95%** |
| Recall       | **78.61%** |
| F1-score     | **61.83%** |

### Confusion Matrix

```
                   Predicted: No    Predicted: Yes
Actual: No              752              283
Actual: Yes              80              294
```

| Cell                    | Count | Meaning                                  |
|-------------------------|-------|------------------------------------------|
| True Negative (TN)      | 752   | Correctly retained customers identified  |
| False Positive (FP)     | 283   | Retained customers incorrectly flagged   |
| False Negative (FN)     | 80    | Churned customers missed                 |
| True Positive (TP)      | 294   | Churned customers correctly flagged      |

### Business Interpretation

- The model catches **294 out of 374 churners** (78.6% recall), leaving only 80 undetected.
- Of the 577 customers flagged as likely-to-churn, 294 (51%) are genuine churners. This gives marketing teams a 2x lift over random outreach (vs. 26.5% baseline churn rate).
- The 283 false positives represent customers who receive retention offers unnecessarily — an acceptable cost given the high lifetime value of prevented churn.

---

## 8. File Manifest

| File                              | Description                                        |
|-----------------------------------|----------------------------------------------------|
| `data.csv`                        | Raw Telco dataset (7,043 rows x 21 columns)        |
| `generate_data.py`                | Fetches remote dataset or generates synthetic data |
| `pipeline.py`                     | Complete ML pipeline (EDA, stats, training, export)|
| `requirements.txt`                | Python dependencies                                |
| `eda_correlation_heatmap.png`     | EDA Plot 1 – Correlation heatmap                   |
| `eda_boxplots_churn.png`          | EDA Plot 2 – Box-plots by churn status             |
| `eda_categorical_churn.png`       | EDA Plot 3 – Contract & internet service churn rates |
| `confusion_matrix_best_model.png` | Confusion matrix for the selected model            |
| `model.pkl`                       | Serialised best-performing sklearn Pipeline        |
| `metrics.json`                    | Machine-readable metrics for all models            |
| `backend_documentation.md`        | This document                                      |
