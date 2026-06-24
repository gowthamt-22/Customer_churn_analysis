# 📉 Customer Churn Analysis & Classification

**Tech Stack:** Python · SQL · scikit-learn · Power BI

---

## 🎯 Project Overview

End-to-end predictive pipeline on 10,000+ synthetic telecom records. Identifies customers at risk of churning and surfaces the key drivers behind churn, enabling targeted retention strategies.

| Metric | Logistic Regression | Decision Tree |
|---|---|---|
| **Accuracy** | 86.25% | **84.00%** |
| **Precision** | 79.30% | 82.40% |
| **Recall** | 86.48% | 73.75% |
| **F1-Score** | 82.74% | 77.84% |
| **ROC-AUC** | 89.79% | 89.70% |

---

## 📁 Repo Structure

```
churn_project/
├── data/
│   ├── generate_data.py          # Synthetic dataset generator (10,000 records)
│   ├── telecom_churn.csv         # Raw dataset
│   └── telecom_churn_scored.csv  # Scored dataset with predictions + risk segments
├── models/
│   ├── logistic_regression.pkl   # Trained LR model + scaler
│   └── decision_tree.pkl         # Trained DT model
├── reports/
│   ├── confusion_matrices.png    # Side-by-side confusion matrices
│   ├── roc_curves.png            # ROC curves for both models
│   ├── feature_importance.png    # Top 15 features (LR & DT)
│   ├── churn_by_drivers.png      # Churn rate by contract / internet / payment
│   ├── tenure_distribution.png   # Tenure histogram by churn status
│   ├── feature_importance.csv    # Feature importance values (Power BI ready)
│   ├── model_metrics.csv         # Model evaluation summary (Power BI ready)
│   └── kpi_summary.json          # High-level KPIs
├── sql/
│   └── churn_analysis.sql        # 10 SQL queries (KPIs, cohorts, revenue-at-risk)
├── churn_pipeline.py             # Main ML pipeline (preprocess → train → evaluate → export)
└── README.md
```

---

## 🔑 Top 3 Churn Drivers

1. **Contract Type** — Month-to-month customers churn at 3–4× the rate of annual contract holders
2. **Payment Method** — Electronic check users show significantly higher churn probability
3. **Internet Service** — Fiber optic customers churn more, likely due to competitive pricing pressure

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/gowthamt-22/customer-churn-analysis.git
cd customer-churn-analysis

# 2. Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl

# 3. Generate dataset
python data/generate_data.py

# 4. Run full ML pipeline
python churn_pipeline.py
```

All outputs (plots, CSVs, model files) are regenerated automatically.

---

## 📊 Power BI Dashboard

Import `data/telecom_churn_scored.csv` into Power BI for the full interactive dashboard.

**Recommended visuals:**
- KPI cards → total customers, churn rate, high-risk count
- Donut chart → churn by contract type
- Bar chart → churn rate by payment method & internet service
- Line chart → churn rate by tenure cohort
- Table → top high-risk customers (Risk_Segment = "High Risk")
- Scatter plot → Monthly Charges vs Churn Probability

---

## 🧪 Reproducibility

- All randomness seeded with `random_state=42`
- 80/20 stratified train-test split
- 5-fold cross-validation reported
- Git tracked from first commit — 100% label consistency enforced via SQL query 8

---

## 👤 Author

**Gowtham Thyagarajan**  
B.E. Computer Science & Engineering | Velalar College of Engineering & Technology  
[LinkedIn](https://www.linkedin.com/in/gowtham-t-8515b3290) · [GitHub](https://github.com/gowthamt-22)
