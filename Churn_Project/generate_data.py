"""
generate_data.py  –  Fetch Telco Churn dataset or generate synthetic fallback.
"""

import os
import sys
import numpy as np
import pandas as pd

RAW_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
OUT_PATH = os.path.join(os.path.dirname(__file__), "data.csv")

def fetch_remote(url: str) -> pd.DataFrame:
    """Try to download the public Telco dataset."""
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=20) as resp:
            df = pd.read_csv(resp)
        print(f"[INFO] Remote dataset fetched: {df.shape}")
        return df
    except Exception as exc:
        print(f"[WARN] Remote fetch failed ({exc}). Falling back to synthetic data.")
        return None


def generate_synthetic(n: int = 700, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic churn dataset."""
    rng = np.random.default_rng(seed)

    gender         = rng.choice(["Male", "Female"], n)
    senior_citizen = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner        = rng.choice(["Yes", "No"], n)
    dependents     = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])
    tenure         = rng.integers(1, 73, n).astype(float)

    phone_service  = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]
    )
    online_security = np.where(
        internet_service == "No", "No internet service",
        rng.choice(["Yes", "No"], n)
    )
    tech_support = np.where(
        internet_service == "No", "No internet service",
        rng.choice(["Yes", "No"], n)
    )
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.24, 0.21]
    )
    paperless_billing = rng.choice(["Yes", "No"], n)
    payment_method = rng.choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"], n
    )

    # MonthlyCharges correlated with internet_service
    base_charge = np.where(
        internet_service == "No", 20,
        np.where(internet_service == "DSL", 45, 75)
    )
    monthly_charges = (base_charge + rng.normal(0, 8, n)).clip(18, 120).round(2)

    # TotalCharges = tenure * MonthlyCharges + noise (some blanks for new customers)
    total_charges = (tenure * monthly_charges + rng.normal(0, 50, n)).clip(0)
    total_charges = np.where(tenure <= 1, np.nan, total_charges)  # realistic NaN
    total_charges = np.round(total_charges, 2)

    # Churn probability driven by contract type, tenure, internet service
    churn_logit = (
        -0.05 * tenure
        + np.where(contract == "Month-to-month", 1.2, 0)
        + np.where(internet_service == "Fiber optic", 0.6, 0)
        + 0.01 * monthly_charges
        - 1.5
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.where(rng.random(n) < churn_prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID":       [f"CUST-{i:04d}" for i in range(1, n + 1)],
        "gender":           gender,
        "SeniorCitizen":    senior_citizen,
        "Partner":          partner,
        "Dependents":       dependents,
        "Tenure":           tenure,
        "PhoneService":     phone_service,
        "InternetService":  internet_service,
        "OnlineSecurity":   online_security,
        "TechSupport":      tech_support,
        "Contract":         contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod":    payment_method,
        "MonthlyCharges":   monthly_charges,
        "TotalCharges":     total_charges,
        "Churn":            churn,
    })
    print(f"[INFO] Synthetic dataset generated: {df.shape}")
    return df


def main():
    df = fetch_remote(RAW_URL)
    if df is None:
        df = generate_synthetic()

    # --- Normalise column names to match pipeline expectations ---
    rename_map = {
        "tenure":          "Tenure",
        "MonthlyCharges":  "MonthlyCharges",
        "TotalCharges":    "TotalCharges",
        "Contract":        "Contract",
        "InternetService": "InternetService",
        "Churn":           "Churn",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns}, inplace=True)

    df.to_csv(OUT_PATH, index=False)
    print(f"[INFO] data.csv saved -> {OUT_PATH}  (rows={len(df)})")


if __name__ == "__main__":
    main()
