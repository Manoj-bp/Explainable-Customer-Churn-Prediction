-- PostgreSQL Schema DDL for Explainable Customer Churn Prediction (churn-xai)
-- Clean setup without migrations / Alembic-free

DROP VIEW IF EXISTS vw_customer_shap CASCADE;
DROP VIEW IF EXISTS vw_high_risk_customers CASCADE;
DROP VIEW IF EXISTS vw_segment_risk CASCADE;
DROP VIEW IF EXISTS vw_churn_summary CASCADE;
DROP VIEW IF EXISTS vw_customer_risk CASCADE;

DROP TABLE IF EXISTS retention_recommendations CASCADE;
DROP TABLE IF EXISTS lime_explanations CASCADE;
DROP TABLE IF EXISTS prediction_explanations CASCADE;
DROP TABLE IF EXISTS predictions CASCADE;
DROP TABLE IF EXISTS model_metrics CASCADE;
DROP TABLE IF EXISTS customers CASCADE;

-- 1. Customers Table (All 21 original attributes + data_split)
CREATE TABLE customers (
    customer_id VARCHAR(50) PRIMARY KEY,
    gender VARCHAR(20),
    senior_citizen VARCHAR(10),
    partner VARCHAR(10),
    dependents VARCHAR(10),
    tenure INTEGER,
    phone_service VARCHAR(10),
    multiple_lines VARCHAR(30),
    internet_service VARCHAR(30),
    online_security VARCHAR(30),
    online_backup VARCHAR(30),
    device_protection VARCHAR(30),
    tech_support VARCHAR(30),
    streaming_tv VARCHAR(30),
    streaming_movies VARCHAR(30),
    contract VARCHAR(30),
    paperless_billing VARCHAR(10),
    payment_method VARCHAR(50),
    monthly_charges FLOAT,
    total_charges FLOAT,
    churn VARCHAR(10),
    data_split VARCHAR(20) NOT NULL DEFAULT 'train',
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_customers_data_split ON customers (data_split);
CREATE INDEX idx_customers_contract ON customers (contract);

-- 2. Model Inferences & Audit Logging
CREATE TABLE predictions (
    id SERIAL PRIMARY KEY,
    customer_id VARCHAR(50) NOT NULL REFERENCES customers(customer_id) ON DELETE CASCADE,
    data_split VARCHAR(20),
    probability FLOAT NOT NULL,
    label INTEGER NOT NULL,
    threshold FLOAT NOT NULL,
    risk_segment VARCHAR(20) NOT NULL,
    model_version VARCHAR(50) NOT NULL DEFAULT 'RandomForest-v2.0',
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_predictions_customer_id ON predictions (customer_id);
CREATE INDEX idx_predictions_risk_segment ON predictions (risk_segment);

-- 3. SHAP Feature Contributions
CREATE TABLE prediction_explanations (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER REFERENCES predictions(id) ON DELETE CASCADE,
    customer_id VARCHAR(50) NOT NULL,
    feature VARCHAR(100) NOT NULL,
    value VARCHAR(100),
    shap_value FLOAT NOT NULL,
    rank INTEGER NOT NULL
);

CREATE INDEX idx_shap_pred_id ON prediction_explanations (prediction_id);

-- 4. LIME Local Surrogate Explanations
CREATE TABLE lime_explanations (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER REFERENCES predictions(id) ON DELETE CASCADE,
    customer_id VARCHAR(50) NOT NULL,
    feature_rule VARCHAR(255) NOT NULL,
    weight FLOAT NOT NULL,
    rank INTEGER NOT NULL
);

CREATE INDEX idx_lime_pred_id ON lime_explanations (prediction_id);

-- 5. Business Retention Recommendations
CREATE TABLE retention_recommendations (
    id SERIAL PRIMARY KEY,
    prediction_id INTEGER REFERENCES predictions(id) ON DELETE CASCADE,
    customer_id VARCHAR(50) NOT NULL,
    risk_factor VARCHAR(255) NOT NULL,
    evidence_value VARCHAR(255) NOT NULL,
    action TEXT NOT NULL,
    priority VARCHAR(20) NOT NULL,
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_recs_pred_id ON retention_recommendations (prediction_id);

-- 6. Model Evaluation Metrics Repository
CREATE TABLE model_metrics (
    id SERIAL PRIMARY KEY,
    model_name VARCHAR(100) NOT NULL,
    metric_name VARCHAR(50) NOT NULL,
    metric_value FLOAT NOT NULL,
    dataset_split VARCHAR(20) NOT NULL,
    threshold_name VARCHAR(50),
    created_at TIMESTAMP WITHOUT TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

-- ---------------------------------------------------------------------------
-- Power BI Ready SQL Views
-- ---------------------------------------------------------------------------

-- View 1: Customer-Level Risk Profile & Account Data
CREATE VIEW vw_customer_risk AS
SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,
    c.tenure,
    c.contract,
    c.payment_method,
    c.internet_service,
    c.monthly_charges,
    c.total_charges,
    c.churn AS actual_churn,
    c.data_split,
    p.probability AS churn_probability,
    p.label AS predicted_churn,
    p.threshold,
    p.risk_segment,
    p.model_version,
    p.created_at AS prediction_date
FROM customers c
LEFT JOIN (
    SELECT p1.*
    FROM predictions p1
    INNER JOIN (
        SELECT customer_id, MAX(id) AS max_id
        FROM predictions
        GROUP BY customer_id
    ) p2 ON p1.id = p2.max_id
) p ON c.customer_id = p.customer_id;

-- View 2: Executive Churn KPI Summary
CREATE VIEW vw_churn_summary AS
SELECT
    COUNT(c.customer_id) AS total_customers,
    SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) AS total_churned,
    ROUND(CAST(1.0 * SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(c.customer_id) AS numeric), 4) AS actual_churn_rate,
    SUM(CASE WHEN p.risk_segment = 'High' THEN 1 ELSE 0 END) AS high_risk_count,
    SUM(CASE WHEN p.risk_segment = 'Medium' THEN 1 ELSE 0 END) AS medium_risk_count,
    SUM(CASE WHEN p.risk_segment = 'Low' THEN 1 ELSE 0 END) AS low_risk_count,
    ROUND(CAST(SUM(CASE WHEN p.risk_segment = 'High' THEN c.monthly_charges * p.probability ELSE 0 END) AS numeric), 2) AS monthly_revenue_at_risk
FROM customers c
LEFT JOIN predictions p ON c.customer_id = p.customer_id;

-- View 3: Cohort & Segment Breakdown
CREATE VIEW vw_segment_risk AS
SELECT
    c.contract,
    CASE
        WHEN c.tenure <= 12 THEN '0-12m'
        WHEN c.tenure <= 24 THEN '13-24m'
        WHEN c.tenure <= 48 THEN '25-48m'
        WHEN c.tenure <= 60 THEN '49-60m'
        ELSE '>60m'
    END AS tenure_bin,
    c.payment_method,
    c.internet_service,
    COUNT(c.customer_id) AS customer_count,
    SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) AS churn_count,
    ROUND(CAST(1.0 * SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(c.customer_id) AS numeric), 4) AS churn_rate,
    ROUND(CAST(AVG(p.probability) AS numeric), 4) AS avg_churn_probability,
    SUM(CASE WHEN p.risk_segment = 'High' THEN 1 ELSE 0 END) AS high_risk_customers
FROM customers c
LEFT JOIN predictions p ON c.customer_id = p.customer_id
GROUP BY
    c.contract,
    CASE
        WHEN c.tenure <= 12 THEN '0-12m'
        WHEN c.tenure <= 24 THEN '13-24m'
        WHEN c.tenure <= 48 THEN '25-48m'
        WHEN c.tenure <= 60 THEN '49-60m'
        ELSE '>60m'
    END,
    c.payment_method,
    c.internet_service;

-- View 4: High-Risk Customers Priority Action List
CREATE VIEW vw_high_risk_customers AS
SELECT
    c.customer_id,
    c.contract,
    c.tenure,
    c.payment_method,
    c.internet_service,
    c.monthly_charges,
    c.total_charges,
    p.probability AS churn_probability,
    p.risk_segment,
    p.model_version
FROM customers c
INNER JOIN predictions p ON c.customer_id = p.customer_id
WHERE p.risk_segment = 'High'
ORDER BY p.probability DESC;

-- View 5: Customer SHAP Explanations for Drill-Down
CREATE VIEW vw_customer_shap AS
SELECT
    pe.customer_id,
    pe.feature,
    pe.value,
    pe.shap_value,
    pe.rank,
    p.probability AS churn_probability,
    p.risk_segment
FROM prediction_explanations pe
INNER JOIN predictions p ON pe.prediction_id = p.id;

