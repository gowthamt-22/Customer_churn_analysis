-- ============================================================
-- churn_analysis.sql
-- Customer Churn Analysis SQL Queries
-- Database: telecom_churn (table: customers)
-- ============================================================

-- ─────────────────────────────────────────────────────────────
-- TABLE SCHEMA (for reference / CREATE)
-- ─────────────────────────────────────────────────────────────
/*
CREATE TABLE customers (
    CustomerID        VARCHAR(15)    PRIMARY KEY,
    Gender            VARCHAR(6),
    SeniorCitizen     TINYINT,        -- 0 = No, 1 = Yes
    Partner           VARCHAR(3),
    Dependents        VARCHAR(3),
    Tenure            INT,
    PhoneService      VARCHAR(3),
    MultipleLines     VARCHAR(20),
    InternetService   VARCHAR(15),
    OnlineSecurity    VARCHAR(20),
    OnlineBackup      VARCHAR(20),
    DeviceProtection  VARCHAR(20),
    TechSupport       VARCHAR(20),
    StreamingTV       VARCHAR(20),
    StreamingMovies   VARCHAR(20),
    Contract          VARCHAR(20),
    PaperlessBilling  VARCHAR(3),
    PaymentMethod     VARCHAR(35),
    MonthlyCharges    DECIMAL(8,2),
    TotalCharges      DECIMAL(10,2),
    Churn             VARCHAR(3),
    LR_Churn_Prob     DECIMAL(5,4),
    DT_Churn_Prob     DECIMAL(5,4),
    LR_Churn_Pred     VARCHAR(3),
    DT_Churn_Pred     VARCHAR(3),
    Risk_Segment      VARCHAR(15)
);
*/

-- ─────────────────────────────────────────────────────────────
-- QUERY 1: Overall Churn KPIs
-- ─────────────────────────────────────────────────────────────
SELECT
    COUNT(*)                                                AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned_count,
    SUM(CASE WHEN Churn = 'No'  THEN 1 ELSE 0 END)         AS retained_count,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)                          AS avg_monthly_charge,
    ROUND(AVG(TotalCharges), 2)                            AS avg_total_charge,
    ROUND(AVG(Tenure), 1)                                  AS avg_tenure_months
FROM customers;


-- ─────────────────────────────────────────────────────────────
-- QUERY 2: Churn Rate by Contract Type (Driver #1)
-- ─────────────────────────────────────────────────────────────
SELECT
    Contract,
    COUNT(*)                                                AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)                          AS avg_monthly_charges
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;


-- ─────────────────────────────────────────────────────────────
-- QUERY 3: Churn Rate by Internet Service Type (Driver #2)
-- ─────────────────────────────────────────────────────────────
SELECT
    InternetService,
    COUNT(*)                                                AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)                          AS avg_monthly_charges,
    ROUND(AVG(Tenure), 1)                                  AS avg_tenure
FROM customers
GROUP BY InternetService
ORDER BY churn_rate_pct DESC;


-- ─────────────────────────────────────────────────────────────
-- QUERY 4: Churn Rate by Payment Method (Driver #3)
-- ─────────────────────────────────────────────────────────────
SELECT
    PaymentMethod,
    COUNT(*)                                                AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;


-- ─────────────────────────────────────────────────────────────
-- QUERY 5: Tenure Cohort Analysis
-- ─────────────────────────────────────────────────────────────
SELECT
    CASE
        WHEN Tenure BETWEEN 1  AND 12  THEN '1 — New (0-12m)'
        WHEN Tenure BETWEEN 13 AND 24  THEN '2 — Early (13-24m)'
        WHEN Tenure BETWEEN 25 AND 36  THEN '3 — Mid (25-36m)'
        WHEN Tenure BETWEEN 37 AND 48  THEN '4 — Loyal (37-48m)'
        ELSE                                 '5 — Veteran (49m+)'
    END                                                     AS tenure_cohort,
    COUNT(*)                                                AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)                          AS avg_monthly_charges
FROM customers
GROUP BY tenure_cohort
ORDER BY tenure_cohort;


-- ─────────────────────────────────────────────────────────────
-- QUERY 6: High-Risk Customer List (for Retention Campaign)
-- ─────────────────────────────────────────────────────────────
SELECT
    CustomerID,
    Contract,
    InternetService,
    PaymentMethod,
    Tenure,
    MonthlyCharges,
    TotalCharges,
    ROUND(LR_Churn_Prob * 100, 1)                          AS churn_probability_pct,
    Risk_Segment
FROM customers
WHERE Risk_Segment = 'High Risk'
  AND Churn = 'No'        -- not yet churned; still actionable
ORDER BY LR_Churn_Prob DESC
LIMIT 100;


-- ─────────────────────────────────────────────────────────────
-- QUERY 7: Revenue at Risk by Segment
-- ─────────────────────────────────────────────────────────────
SELECT
    Risk_Segment,
    COUNT(*)                                                AS customer_count,
    ROUND(SUM(MonthlyCharges), 2)                          AS monthly_revenue,
    ROUND(AVG(MonthlyCharges), 2)                          AS avg_monthly_charge,
    ROUND(SUM(MonthlyCharges) * 12, 2)                     AS annualised_revenue_at_risk
FROM customers
WHERE Churn = 'No'
GROUP BY Risk_Segment
ORDER BY
    CASE Risk_Segment
        WHEN 'High Risk'   THEN 1
        WHEN 'Medium Risk' THEN 2
        WHEN 'Low Risk'    THEN 3
    END;


-- ─────────────────────────────────────────────────────────────
-- QUERY 8: Model Performance Summary (label consistency check)
-- ─────────────────────────────────────────────────────────────
SELECT
    'Logistic Regression'                                   AS model,
    COUNT(*)                                                AS total_predictions,
    SUM(CASE WHEN LR_Churn_Pred = Churn THEN 1 ELSE 0 END) AS correct,
    ROUND(
        100.0 * SUM(CASE WHEN LR_Churn_Pred = Churn THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS accuracy_pct,
    -- Label consistency: all predictions must be 'Yes' or 'No' only
    SUM(CASE WHEN LR_Churn_Pred NOT IN ('Yes','No') THEN 1 ELSE 0 END) AS invalid_labels
FROM customers
UNION ALL
SELECT
    'Decision Tree',
    COUNT(*),
    SUM(CASE WHEN DT_Churn_Pred = Churn THEN 1 ELSE 0 END),
    ROUND(
        100.0 * SUM(CASE WHEN DT_Churn_Pred = Churn THEN 1 ELSE 0 END) / COUNT(*), 2
    ),
    SUM(CASE WHEN DT_Churn_Pred NOT IN ('Yes','No') THEN 1 ELSE 0 END)
FROM customers;


-- ─────────────────────────────────────────────────────────────
-- QUERY 9: Senior Citizen Churn Comparison
-- ─────────────────────────────────────────────────────────────
SELECT
    CASE SeniorCitizen WHEN 1 THEN 'Senior' ELSE 'Non-Senior' END AS segment,
    COUNT(*)                                                AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)                          AS avg_monthly_charges
FROM customers
GROUP BY SeniorCitizen;


-- ─────────────────────────────────────────────────────────────
-- QUERY 10: Cross-tab — Contract × Internet Service Churn Heat
-- ─────────────────────────────────────────────────────────────
SELECT
    Contract,
    InternetService,
    COUNT(*)                                                AS total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)         AS churned,
    ROUND(
        100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2
    )                                                       AS churn_rate_pct
FROM customers
GROUP BY Contract, InternetService
ORDER BY churn_rate_pct DESC;
