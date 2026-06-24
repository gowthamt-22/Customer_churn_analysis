"""
generate_data.py
Generates a synthetic telecom churn dataset with 10,000 records.
Mirrors real-world distributions from IBM Telco churn studies.
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 10000

# --- Demographics ---
customer_ids = [f"CUST-{str(i).zfill(5)}" for i in range(1, N + 1)]
gender = np.random.choice(["Male", "Female"], size=N)
senior_citizen = np.random.choice([0, 1], size=N, p=[0.84, 0.16])
partner = np.random.choice(["Yes", "No"], size=N, p=[0.48, 0.52])
dependents = np.random.choice(["Yes", "No"], size=N, p=[0.30, 0.70])

# --- Tenure (months) ---
tenure = np.random.exponential(scale=28, size=N).astype(int).clip(1, 72)

# --- Services ---
phone_service = np.random.choice(["Yes", "No"], size=N, p=[0.90, 0.10])
multiple_lines = np.where(
    phone_service == "No", "No phone service",
    np.random.choice(["Yes", "No"], size=N, p=[0.42, 0.58])
)
internet_service = np.random.choice(
    ["DSL", "Fiber optic", "No"], size=N, p=[0.34, 0.44, 0.22]
)
online_security = np.where(
    internet_service == "No", "No internet service",
    np.random.choice(["Yes", "No"], size=N, p=[0.29, 0.71])
)
online_backup = np.where(
    internet_service == "No", "No internet service",
    np.random.choice(["Yes", "No"], size=N, p=[0.34, 0.66])
)
device_protection = np.where(
    internet_service == "No", "No internet service",
    np.random.choice(["Yes", "No"], size=N, p=[0.34, 0.66])
)
tech_support = np.where(
    internet_service == "No", "No internet service",
    np.random.choice(["Yes", "No"], size=N, p=[0.29, 0.71])
)
streaming_tv = np.where(
    internet_service == "No", "No internet service",
    np.random.choice(["Yes", "No"], size=N, p=[0.38, 0.62])
)
streaming_movies = np.where(
    internet_service == "No", "No internet service",
    np.random.choice(["Yes", "No"], size=N, p=[0.39, 0.61])
)

# --- Contract & Billing ---
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"], size=N, p=[0.55, 0.21, 0.24]
)
paperless_billing = np.random.choice(["Yes", "No"], size=N, p=[0.59, 0.41])
payment_method = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    size=N, p=[0.34, 0.23, 0.22, 0.21]
)

# --- Charges ---
monthly_charges = np.where(
    internet_service == "No",
    np.random.uniform(18, 30, N),
    np.where(
        internet_service == "DSL",
        np.random.uniform(45, 75, N),
        np.random.uniform(65, 110, N)
    )
).round(2)

total_charges = (monthly_charges * tenure * np.random.uniform(0.95, 1.05, N)).round(2)

# --- Churn label (realistic ~26.5% churn rate) ---
# Churn probability driven by key factors
churn_prob = (
    0.05
    + 0.25 * (contract == "Month-to-month")
    + 0.15 * (internet_service == "Fiber optic")
    + 0.10 * (payment_method == "Electronic check")
    + 0.10 * (online_security == "No")
    + 0.08 * (tech_support == "No")
    - 0.20 * (tenure > 36)
    - 0.10 * (contract == "Two year")
    + np.random.normal(0, 0.05, N)
).clip(0.02, 0.95)

churn_raw = np.random.binomial(1, churn_prob)
churn = np.where(churn_raw == 1, "Yes", "No")

# --- Build DataFrame ---
df = pd.DataFrame({
    "CustomerID": customer_ids,
    "Gender": gender,
    "SeniorCitizen": senior_citizen,
    "Partner": partner,
    "Dependents": dependents,
    "Tenure": tenure,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless_billing,
    "PaymentMethod": payment_method,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
    "Churn": churn
})

df.to_csv("/home/claude/churn_project/data/telecom_churn.csv", index=False)
print(f"Dataset created: {len(df)} records | Churn rate: {df['Churn'].eq('Yes').mean():.1%}")
print(df["Churn"].value_counts())
