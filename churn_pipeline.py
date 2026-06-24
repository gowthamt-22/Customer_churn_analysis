"""
churn_pipeline.py
End-to-end customer churn prediction pipeline.
Models: Logistic Regression + Decision Tree
Output: trained models, evaluation metrics, feature importance, Power BI export
"""

import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("CUSTOMER CHURN ANALYSIS PIPELINE")
print("=" * 60)

df = pd.read_csv("data/telecom_churn.csv")
print(f"\n[1] Data loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"    Churn rate: {df['Churn'].eq('Yes').mean():.1%}")

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2] Preprocessing...")

df_model = df.copy()

# Encode binary categoricals
binary_cols = ["Gender", "Partner", "Dependents", "PhoneService",
               "PaperlessBilling", "Churn"]
le = LabelEncoder()
for col in binary_cols:
    df_model[col] = le.fit_transform(df_model[col])

# One-hot encode multi-class categoricals
ohe_cols = ["MultipleLines", "InternetService", "OnlineSecurity",
            "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaymentMethod"]
df_model = pd.get_dummies(df_model, columns=ohe_cols, drop_first=True)

# Drop ID column
df_model.drop(columns=["CustomerID"], inplace=True)

X = df_model.drop(columns=["Churn"])
y = df_model["Churn"]

feature_names = X.columns.tolist()
print(f"    Features after encoding: {len(feature_names)}")

# Train / test split — stratified
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train: {len(X_train)} | Test: {len(X_test)}")

# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────
print("\n[3] Training models...")

# Scale for logistic regression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# — Logistic Regression —
lr = LogisticRegression(max_iter=1000, random_state=42, C=0.5)
lr.fit(X_train_sc, y_train)
lr_pred  = lr.predict(X_test_sc)
lr_proba = lr.predict_proba(X_test_sc)[:, 1]

# — Decision Tree —
dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=30, random_state=42)
dt.fit(X_train, y_train)
dt_pred  = dt.predict(X_test)
dt_proba = dt.predict_proba(X_test)[:, 1]

# ─────────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────────
print("\n[4] Evaluation metrics...")

def evaluate(name, y_true, y_pred, y_proba):
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    auc  = roc_auc_score(y_true, y_proba)
    print(f"\n  ── {name} ──")
    print(f"    Accuracy : {acc:.4f}")
    print(f"    Precision: {prec:.4f}")
    print(f"    Recall   : {rec:.4f}")
    print(f"    F1-Score : {f1:.4f}")
    print(f"    ROC-AUC  : {auc:.4f}")
    return {"model": name, "accuracy": round(acc,4), "precision": round(prec,4),
            "recall": round(rec,4), "f1": round(f1,4), "roc_auc": round(auc,4)}

lr_metrics = evaluate("Logistic Regression", y_test, lr_pred, lr_proba)
dt_metrics = evaluate("Decision Tree",       y_test, dt_pred, dt_proba)

# Cross-validation (5-fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
lr_cv = cross_val_score(lr, X_train_sc, y_train, cv=cv, scoring="accuracy")
dt_cv = cross_val_score(dt, X_train,    y_train, cv=cv, scoring="accuracy")
print(f"\n  Cross-val (5-fold):")
print(f"    LR CV Accuracy: {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")
print(f"    DT CV Accuracy: {dt_cv.mean():.4f} ± {dt_cv.std():.4f}")

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
print("\n[5] Feature importance (top 15)...")

# LR coefficients
lr_coef = pd.Series(np.abs(lr.coef_[0]), index=feature_names).sort_values(ascending=False)
# DT feature importance
dt_imp  = pd.Series(dt.feature_importances_, index=feature_names).sort_values(ascending=False)

top15_lr = lr_coef.head(15)
top15_dt = dt_imp.head(15)

print("\n  Top 3 Churn Drivers (Decision Tree):")
for i, (feat, imp) in enumerate(dt_imp.head(3).items(), 1):
    print(f"    {i}. {feat} ({imp:.4f})")

# ─────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────
print("\n[6] Generating visualizations...")
os.makedirs("reports", exist_ok=True)

PALETTE = {"churn": "#E74C3C", "no_churn": "#2ECC71", "lr": "#3498DB", "dt": "#E67E22"}

# ── 6a. Confusion Matrices ──
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold")
for ax, (name, pred) in zip(axes, [("Logistic Regression", lr_pred), ("Decision Tree", dt_pred)]):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"], ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("reports/confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6b. ROC Curves ──
fig, ax = plt.subplots(figsize=(8, 6))
for name, proba, color in [
    ("Logistic Regression", lr_proba, PALETTE["lr"]),
    ("Decision Tree",       dt_proba, PALETTE["dt"])
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.3f})")
ax.plot([0,1],[0,1],"k--", lw=1)
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curves — Churn Classification")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6c. Feature Importance ──
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
top15_lr.sort_values().plot(kind="barh", ax=axes[0], color=PALETTE["lr"])
axes[0].set_title("Top 15 Features — Logistic Regression (|Coefficient|)")
axes[0].set_xlabel("Absolute Coefficient")

top15_dt.sort_values().plot(kind="barh", ax=axes[1], color=PALETTE["dt"])
axes[1].set_title("Top 15 Features — Decision Tree (Gini Importance)")
axes[1].set_xlabel("Feature Importance")
plt.tight_layout()
plt.savefig("reports/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6d. Churn Distribution by Key Features ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Churn Rate by Key Drivers", fontsize=13, fontweight="bold")

churn_by_contract = df.groupby("Contract")["Churn"].apply(lambda x: (x=="Yes").mean())
churn_by_internet = df.groupby("InternetService")["Churn"].apply(lambda x: (x=="Yes").mean())
churn_by_payment  = df.groupby("PaymentMethod")["Churn"].apply(lambda x: (x=="Yes").mean())

for ax, data, title in zip(axes,
    [churn_by_contract, churn_by_internet, churn_by_payment],
    ["Contract Type", "Internet Service", "Payment Method"]):
    bars = ax.bar(data.index, data.values * 100,
                  color=[PALETTE["churn"] if v > 0.28 else PALETTE["no_churn"] for v in data.values])
    ax.set_title(title); ax.set_ylabel("Churn Rate (%)")
    ax.set_xticklabels(data.index, rotation=15, ha="right")
    for bar, val in zip(bars, data.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1%}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig("reports/churn_by_drivers.png", dpi=150, bbox_inches="tight")
plt.close()

# ── 6e. Tenure vs Churn ──
fig, ax = plt.subplots(figsize=(10, 5))
churned    = df[df["Churn"] == "Yes"]["Tenure"]
not_churned = df[df["Churn"] == "No"]["Tenure"]
ax.hist(not_churned, bins=30, alpha=0.6, color=PALETTE["no_churn"], label="No Churn", edgecolor="white")
ax.hist(churned,     bins=30, alpha=0.6, color=PALETTE["churn"],    label="Churned",  edgecolor="white")
ax.set_xlabel("Tenure (months)"); ax.set_ylabel("Count")
ax.set_title("Tenure Distribution by Churn Status")
ax.legend(); ax.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("reports/tenure_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

print("    Saved 5 plots to reports/")

# ─────────────────────────────────────────────
# 7. POWER BI EXPORT
# ─────────────────────────────────────────────
print("\n[7] Exporting Power BI-ready data...")

# Scored dataset (all records with predictions)
X_all_sc = scaler.transform(X)
df_scored = df.copy()
df_scored["Churn_Actual"]      = df["Churn"]
df_scored["LR_Churn_Prob"]     = lr.predict_proba(X_all_sc)[:, 1].round(4)
df_scored["DT_Churn_Prob"]     = dt.predict_proba(X.values)[:, 1].round(4)
df_scored["LR_Churn_Pred"]     = np.where(df_scored["LR_Churn_Prob"] >= 0.5, "Yes", "No")
df_scored["DT_Churn_Pred"]     = np.where(df_scored["DT_Churn_Prob"] >= 0.5, "Yes", "No")
df_scored["Risk_Segment"]      = pd.cut(
    df_scored["LR_Churn_Prob"],
    bins=[0, 0.30, 0.60, 1.0],
    labels=["Low Risk", "Medium Risk", "High Risk"]
)

df_scored.to_csv("data/telecom_churn_scored.csv", index=False)

# Model metrics summary for Power BI card visuals
metrics_df = pd.DataFrame([lr_metrics, dt_metrics])
metrics_df.to_csv("reports/model_metrics.csv", index=False)

# Feature importance export
feat_imp_df = pd.DataFrame({
    "Feature": feature_names,
    "LR_Coefficient": np.abs(lr.coef_[0]),
    "DT_Importance": dt.feature_importances_
}).sort_values("DT_Importance", ascending=False)
feat_imp_df.to_csv("reports/feature_importance.csv", index=False)

# Aggregated KPIs for Power BI
kpi = {
    "total_customers": len(df),
    "total_churned": int((df["Churn"] == "Yes").sum()),
    "overall_churn_rate": round((df["Churn"] == "Yes").mean() * 100, 2),
    "high_risk_customers": int((df_scored["Risk_Segment"] == "High Risk").sum()),
    "lr_accuracy": lr_metrics["accuracy"],
    "dt_accuracy": dt_metrics["accuracy"],
    "lr_auc": lr_metrics["roc_auc"],
    "dt_auc": dt_metrics["roc_auc"],
    "top_driver_1": dt_imp.index[0],
    "top_driver_2": dt_imp.index[1],
    "top_driver_3": dt_imp.index[2],
}
with open("reports/kpi_summary.json", "w") as f:
    json.dump(kpi, f, indent=2)

print(f"    Scored dataset: {len(df_scored)} rows → data/telecom_churn_scored.csv")
print(f"    Metrics CSV, Feature Importance CSV, KPI JSON → reports/")

# ─────────────────────────────────────────────
# 8. SAVE MODELS
# ─────────────────────────────────────────────
print("\n[8] Saving models...")
os.makedirs("models", exist_ok=True)
with open("models/logistic_regression.pkl", "wb") as f:
    pickle.dump({"model": lr, "scaler": scaler, "features": feature_names}, f)
with open("models/decision_tree.pkl", "wb") as f:
    pickle.dump({"model": dt, "features": feature_names}, f)
print("    models/logistic_regression.pkl")
print("    models/decision_tree.pkl")

# ─────────────────────────────────────────────
# 9. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("PIPELINE COMPLETE — SUMMARY")
print("=" * 60)
print(f"  Records processed : {len(df):,}")
print(f"  Churn rate        : {kpi['overall_churn_rate']}%")
print(f"  High-risk flagged : {kpi['high_risk_customers']:,}")
print(f"  LR Accuracy       : {kpi['lr_accuracy']:.1%}")
print(f"  DT Accuracy       : {kpi['dt_accuracy']:.1%}")
print(f"  Top Churn Drivers :")
print(f"    1. {kpi['top_driver_1']}")
print(f"    2. {kpi['top_driver_2']}")
print(f"    3. {kpi['top_driver_3']}")
print("=" * 60)
