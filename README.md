# ChurnSense – Explainable Customer Churn Prediction & Retention Intelligence

An end-to-end Machine Learning and Explainable AI (XAI) system for predicting customer churn in telecommunications. Built with **Scikit-Learn**, **XGBoost**, **CatBoost**, **SHAP**, **LIME**, **FastAPI**, **PostgreSQL (SQLAlchemy)**, and **Streamlit**.
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://explainable-customer-churn-prediction-njp73jnibx4sh6shpyzmrg.streamlit.app/)

---

## 📌 Executive Summary & Architecture

Customer retention is crucial in telecommunications, where acquisition costs exceed retention costs by 5x. This project delivers an enterprise-ready pipeline that not only identifies high-risk churners with high recall (**85.4%** under proactive retention thresholds), but also explains **why** each customer is at risk using cooperative game theory (SHAP) and outputs **tailored retention actions**.

```
churn-xai/
├── frontend/
│   ├── assets/               # ChurnSense logo & branding assets
│   ├── settings.py           # Frontend API URL configuration
│   └── streamlit_app.py      # Interactive business dashboard
├── app/
│   └── streamlit_app.py      # Compatibility entry point for existing Streamlit deployments
├── backend/
│   ├── api/
│   │   └── main.py           # Production FastAPI service (/health, /predict, /explain)
│   ├── data/
│   │   ├── raw/              # Kaggle Telco Churn CSV (7,043 rows)
│   │   └── processed/        # Stratified Train (70%), Val (15%), Test (15%) parquets
│   ├── src/
│   │   ├── config.py         # Global settings, paths, seeds, feature definitions
│   │   ├── preprocessing.py  # Data preprocessing and feature pipeline
│   │   ├── train.py          # Model training and tuning
│   │   ├── evaluate.py       # Evaluation and threshold optimization
│   │   ├── explain.py        # SHAP/LIME and retention recommendations
│   │   ├── predict.py        # Inference engine
│   │   └── database.py       # SQLAlchemy models and connection pooling
│   ├── tests/                # Automated backend and frontend settings tests
│   ├── models/               # Serialized model, preprocessor, and benchmark tables
│   ├── reports/figures/      # Diagnostic and SHAP figures
│   ├── docs/                 # Backend and Power BI documentation
│   ├── sql/                  # Database schema
│   └── scripts/              # Batch scoring and export utilities
├── requirements.txt          # Shared Python dependencies
├── run_all.ps1
├── run_all.sh
├── .env.example
└── README.md
```

---

## 📊 Dataset & Exploratory Findings

- **Source**: Kaggle Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).
- **Volume**: 7,043 customers, 21 initial attributes.
- **Target Distribution**: Non-Churn: **5,174 (73.46%)** vs Churn: **1,869 (26.54%)** ($\sim 2.77:1$ class imbalance).
- **Known Quirks Handled**:
  - `TotalCharges`: Contained 11 rows with blank strings (`" "`). Inspection confirmed all 11 rows had `tenure == 0` (brand-new customers). For these zero-tenure rows, `TotalCharges` is set to `0.0` (not median-imputed, since a new customer with zero months cannot have total charges).
  - `SeniorCitizen`: Encoded as numeric 0/1; standardized alongside categorical flags.
  - `customerID`: Dropped from modeling feature space to avoid spurious memorization.

---

## 🛠️ Feature Engineering & Preprocessing

Custom Scikit-Learn compatible transformer (`TelcoFeatureEngineer`) engineered high-signal domain features:
1. **`tenure_bin`**: Discretized customer lifecycle into `0-12m`, `13-24m`, `25-48m`, `49-60m`, `>60m`.
2. **`charges_per_tenure`**: `TotalCharges / tenure` when `tenure > 0`, else `MonthlyCharges`. Measures historical spend velocity without exploding for zero-tenure customers.
3. **`total_services_count`**: Cumulative active services subscribed (phone, lines, internet, streaming, tech support, online security).
4. **`is_automatic_payment`**: Automated billing indicator (Bank transfer / Credit card).
5. **`has_streaming_bundle`**: Combined Streaming TV + Streaming Movies indicator.

**Anti-Leakage Partitioning**:
- **Train (70%)**: 4,930 samples (Churn: 26.53%)
- **Validation (15%)**: 1,056 samples (Churn: 26.52%)
- **Test (15%)**: 1,057 samples (Churn: 26.58%)
- Transformations (imputation medians, standard scalers, one-hot categories) are fitted **strictly on the training partition**.

---

## 🏆 Model Benchmarking & Empirical Results

### Model Selection Rule (Declared A Priori)
1. **Primary criterion**: Rank candidate models by 5-fold cross-validation ROC-AUC and PR-AUC.
2. **Secondary criterion**: If models have comparable AUC scores (within one cross-validation standard deviation), prioritize Recall at fixed precision (Precision >= 0.50), followed by probability calibration (lowest Brier score on validation data).
3. **Parsimony / Explainability**: If performance differences remain within one CV standard deviation, prefer the more explainable and parsimonious model.
*Note: Model selection and decision thresholds are established strictly on training CV and validation data BEFORE evaluating the test set.*

### Stratified 5-Fold Cross-Validation Benchmark (Actual Generated Results)
*Evaluated using the unified anti-leakage pipeline (`TelcoFeatureEngineer` -> `ColumnTransformer` -> `[SMOTE]` -> `Model`) with SMOTE applied strictly inside training folds.*

| Model | Imbalance Strategy | CV ROC-AUC | ROC-AUC Std | PR-AUC | F1-Score | Recall | Precision | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **Class Weights** | **0.8466** | **±0.0096** | **0.6688** | **0.6315** | 0.7920 | 0.5253 | 0.7546 |
| **CatBoost** | **Class Weights** | 0.8463 | ±0.0103 | 0.6688 | 0.6257 | 0.7867 | 0.5197 | 0.7499 |
| **Random Forest** | **SMOTE** | 0.8449 | ±0.0097 | 0.6638 | 0.6285 | 0.7408 | 0.5461 | 0.7675 |
| **Logistic Regression** | **Class Weights** | 0.8446 | ±0.0101 | 0.6617 | 0.6280 | **0.8035** | 0.5156 | 0.7473 |
| **Logistic Regression** | **SMOTE** | 0.8434 | ±0.0102 | 0.6625 | 0.6236 | 0.7920 | 0.5145 | 0.7460 |
| **CatBoost** | **SMOTE** | 0.8430 | ±0.0121 | 0.6642 | 0.6190 | 0.6277 | **0.6109** | **0.7949** |
| **XGBoost** | **Class Weights** | 0.8425 | ±0.0110 | 0.6647 | 0.6232 | 0.7836 | 0.5175 | 0.7483 |
| **XGBoost** | **SMOTE** | 0.8417 | ±0.0110 | 0.6602 | 0.6225 | 0.6598 | 0.5898 | 0.7876 |

> **Key Finding**: Cost-sensitive Class Weighting consistently outperformed SMOTE across tree and linear models. Synthetic oversampling in this feature space slightly degrades precision without offering superior recall.

### Optuna Hyperparameter Optimization (All 4 Models)
All 4 models were tuned across 15 trials using 5-fold CV on training data:
- **Logistic Regression**: `C=0.0166`, `penalty=l2` -> CV ROC-AUC: **0.8447**
- **Random Forest**: `n_estimators=184`, `max_depth=7`, `min_samples_split=6`, `min_samples_leaf=3` -> CV ROC-AUC: **0.8477**
- **XGBoost**: `n_estimators=116`, `max_depth=3`, `learning_rate=0.0416`, `subsample=0.86`, `colsample_bytree=0.74` -> CV ROC-AUC: **0.8476**
- **CatBoost**: `iterations=248`, `depth=4`, `learning_rate=0.0430`, `l2_leaf_reg=4.95` -> CV ROC-AUC: **0.8478**

### Held-Out Test Set Comparison (1,057 Samples, Evaluated Once)
*Ranked by test set ROC-AUC at default threshold (th=0.50). All differences are within 1 CV standard deviation (±0.0096).*

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score | Lift (Top Decile) | Precision@100 | Precision@200 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CatBoost** | 74.08% | 50.84% | 75.80% | 0.6086 | **0.8406** | **0.6628** | 0.1610 | **2.79x** | **74.00%** | **67.00%** |
| **Logistic Regression** | 74.93% | 51.91% | **77.22%** | 0.6209 | 0.8384 | 0.6391 | 0.1636 | 2.65x | 72.00% | 65.50% |
| **Random Forest (Selected)** | **75.50%** | **52.71%** | 76.16% | **0.6230** | 0.8380 | 0.6609 | **0.1604** | 2.72x | **74.00%** | 66.50% |
| **XGBoost** | 73.42% | 50.00% | 76.87% | 0.6059 | 0.8377 | 0.6528 | 0.1639 | 2.72x | 73.00% | 66.00% |

---

## 🎯 Decision Threshold Optimization
*Thresholds tuned strictly on Validation data (0 test set leakage) and evaluated on held-out test data.*
*Cost assumptions: Customer LTV = $500, Retention Offer Cost = $50.*

| Threshold Regime | Threshold | Validation Basis | Test Recall | Test Precision | Test F1 | Test Net Savings | Strategic Use Case |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Default** | `0.50` | Uncalibrated baseline | 76.16% | 52.71% | **0.6230** | $86,700 | Standard operational cutoff |
| **F1-Optimal** | `0.57` | Maximize validation F1 (0.6418) | 70.11% | **55.65%** | 0.6205 | $80,800 | Balanced resource allocation |
| **Recall-Priority** | `0.46` | Maximize F1 with Recall >= 85% | 80.07% | 50.68% | 0.6207 | $90,300 | High-risk customer capture |
| **Cost-Based** | `0.27` | Maximize Net Benefit on validation | **91.81%** | 41.02% | 0.5670 | **$97,550** | Maximum financial retention ROI |

---

## 🔍 Model Explainability (SHAP & LIME)

### Top 5 Global Churn Drivers (SHAP Game-Theoretic Attribution)
1. **`Contract_Monthly` (+0.0825 mean |SHAP|)**: Monthly contracts lack long-term commitment, exhibiting higher churn rates (42.7%) compared to Two year contracts (2.8%).
2. **`InternetService_Fiber optic` (+0.0524 mean |SHAP|)**: Fiber users experience higher monthly rates and heightened sensitivity to speed interruptions.
3. **`tenure` (-0.0435 mean |SHAP|)**: Higher tenure strongly protects against churn. Customers beyond 24 months have established habitual usage.
4. **`Contract_Two year` (-0.0349 mean |SHAP|)**: Two-year lock-in significantly reduces churn (2.8% churn rate).
5. **`tenure_bin_0-12m` (+0.0308 mean |SHAP|)**: First-year subscribers show acute early-stage vulnerability.

### SHAP-vs-LIME Explainability Consensus
Evaluated across a cohort sample of 50 test customers:
- **Top-5 Feature Overlap**: **67.2%** consensus between local linear surrogate and tree-based Shapley values.
- **Spearman Rank Correlation**: **0.2960** mean rank agreement across top influential drivers.

### Plain-Language Business Translation Engine
The system translates individual SHAP attributions and raw account attributes into targeted retention playbooks:
- *Monthly contract* $\rightarrow$ Offer 1-year contract migration with a 15% discount for the first 6 months.
- *Short tenure (<12m)* $\rightarrow$ Enroll in proactive onboarding workflow and schedule a 30-day customer success check-in call.
- *Fiber optic without TechSupport* $\rightarrow$ Complimentary 3-month TechSupport trial and router diagnostic (offered only when customer lacks TechSupport).
- *Manual payment method* $\rightarrow$ Incentivize enrollment in automatic bank/credit card debit with a one-time $10 account credit.
- *High monthly charges (>=$70)* $\rightarrow$ Billing rightsizing review to eliminate unused features or optimize bundle tier.

---

## 🚀 Quickstart & Run Instructions

### 1. Environment Setup
```bash
# Clone and enter directory
cd churn-xai

# Install dependencies
pip install -r requirements.txt
```
FastAPI initializes its PostgreSQL tables when it starts. Set `DATABASE_URL` in `.env` before launching the API; see [PostgreSQL Setup & Batch Scoring](#9-postgresql-setup--batch-scoring).

### 2. Run Data Preprocessing & Splitting
```bash
cd backend
python -m src.preprocessing
```

### 3. Train Models & Benchmark
```bash
python -m src.train
```

### 4. Evaluate & Tune Thresholds
```bash
python -m src.evaluate
```

### 5. Generate SHAP & LIME Visualizations
```bash
python -m src.explain
```

### 6. Run Automated Test Suite
```bash
pytest -v
```
*(All 53 automated tests covering preprocessing, feature engineering, prediction, API schemas, database, explainability, and frontend settings pass.)*

### 7. Launch FastAPI REST Service
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Endpoints:
  - `GET  /health` - System readiness and model metadata.
  - `GET  /customers/{customer_id}` - Retrieve stored customer account profile from database.
  - `POST /predict/{customer_id}` - Customer ID-based scoring with SHAP, LIME, and retention recommendations.
  - `POST /predict` - Direct inference for raw feature payload.
  - `POST /explain` - Direct explanation for raw feature payload.
  - `POST /predict/batch` - Multi-customer batch scoring.
  - `GET  /predictions/recent` - In-database audit history of scored customers.
  - `GET  /predictions/history` - Filterable historical predictions with risk segments.
  - `GET  /model/metrics` - Model evaluation and benchmark metrics.

### 8. Launch Streamlit Interactive Dashboard
```bash
streamlit run ../frontend/streamlit_app.py
```
Dashboard features:
1. **Model Performance**: CV leaderboard, test set comparison, validation-selected thresholds, diagnostic curves.
2. **Customer Churn Prediction (Live ID-Based)**: Search existing customer by ID, view basic account profile, churn probability & risk segment, SHAP feature attributions, LIME surrogate rules, prioritized retention recommendations, complete customer profile, and optional manual prediction.
3. **Explainable AI**: SHAP beeswarm, bar importance, interaction plots, and LIME comparative consensus.
4. **Prediction History**: Filterable audit trail of persisted customer inferences.

---

## 📸 Generated Visualizations & Artifacts Section

All publication figures are located in `backend/reports/figures/`:
- `01_churn_distribution.png`: Target class imbalance breakdown.
- `02_churn_by_contract.png`: Churn percentages across contract tiers.
- `03_churn_by_tenure_distribution.png`: Customer tenure KDE distribution.
- `04_churn_by_charges.png`: Monthly & Total charges boxplots.
- `05_churn_by_internet_techsupport.png`: Fiber optic vs TechSupport churn.
- `06_churn_by_payment_method.png`: Payment method churn rates.
- `07_correlation_heatmap.png`: Feature correlation matrix.
- `08_threshold_tuning_curve.png`: Precision, Recall, and F1 trade-offs.
- `09_confusion_matrices.png`: Confusion matrices at 0.50 vs 0.48 thresholds.
- `10_roc_curves_comparison.png`: Comparative ROC curves across all 4 models.
- `11_pr_curves_comparison.png`: Precision-Recall curves.
- `12_calibration_curve.png`: Probability calibration & Brier score.
- `13_shap_global_beeswarm.png`: Global SHAP beeswarm summary plot.
- `14_shap_global_bar_importance.png`: Mean absolute SHAP value bar chart.
- `15_shap_dependence_tenure.png`: Tenure dependence with MonthlyCharges interaction.
- `16_shap_dependence_monthlycharges.png`: MonthlyCharges dependence plot.
- `17_shap_dependence_contract.png`: Charges per tenure dependence plot.
- `18_shap_local_waterfall_high_risk.png`: Local SHAP waterfall for high-risk customer.
- `19_shap_local_waterfall_low_risk.png`: Local SHAP waterfall for low-risk customer.
- `20_lime_explanation_high_risk.png`: LIME local surrogate comparison.
- `21_shap_lime_agreement.png`: SHAP vs LIME agreement & rank correlation chart.

### 9. PostgreSQL Setup & Batch Scoring

**Prerequisites**: PostgreSQL 14+ installed and running locally.

```powershell
# Windows PowerShell: create the database
& "C:\Program Files\PostgreSQL\18\bin\psql.exe" -U postgres -c "CREATE DATABASE churn_db;"

# Set your connection string (replace password as needed)
$env:DATABASE_URL = "postgresql://postgres:YOUR_PASSWORD@localhost:5432/churn_db"

# Or persist it in .env (see .env.example)
```

```bash
# Linux / macOS
createdb -U postgres churn_db
export DATABASE_URL="postgresql://postgres:YOUR_PASSWORD@localhost:5432/churn_db"
```

**Batch score all 7,043 customers and populate all 6 tables + 5 views:**
```bash
python scripts/score_all_customers.py
```
Expected output: 7,043 customers, 7,043 predictions, 35,215 SHAP records, 1,000 LIME records, 13,445 retention recommendations, 52 model metrics.

**Export views to CSV for Power BI (no live DB required):**
```bash
python scripts/export_views_to_csv.py
```

### 10. One-Command Orchestration

**Windows (PowerShell):**
```powershell
# Run the full pipeline end-to-end
cd ..
.\run_all.ps1
```

**Linux / macOS (Bash):**
```bash
cd ..
bash run_all.sh
```

---

## 🌐 Deploy Online

The dashboard and API run as separate services. The FastAPI service also requires a reachable PostgreSQL database.

1. Create a managed PostgreSQL database and keep its connection URL private.
2. In Render, create a Blueprint from this repository and use the included `render.yaml`. Enter the PostgreSQL URL when prompted for `DATABASE_URL`. The API initializes its tables and reporting views on startup.
3. In Streamlit Community Cloud, deploy `frontend/streamlit_app.py` from the `main` branch. In the app's **Settings → Secrets**, add:

   ```toml
   API_BASE_URL = "https://<your-render-api>.onrender.com"
   ```

4. Open `https://<your-render-api>.onrender.com/health` to verify the API, then open the Streamlit app.

The legacy `app/streamlit_app.py` entry point remains available for an existing Streamlit deployment configured to that path.

For local development, `API_BASE_URL` can be set as an environment variable; otherwise the dashboard uses `http://127.0.0.1:8000`. Never commit `DATABASE_URL` or Streamlit secrets. Review the Render instance plan and resource limits before deploying; the ML dependencies may need more memory than a minimal instance.

## ⚠️ Limitations & Future Work

1. **Concept Drift & Covariate Shift**:
   - Customer preferences and pricing competitive landscapes change over time.
   - *Future Work*: Integrate Evidently AI or Whylogs into the FastAPI pipeline to monitor population stability index (PSI) and feature drift against baseline distributions.
2. **Fairness & Algorithmic Bias**:
   - Features like `gender` and `SeniorCitizen` must be monitored for disparate impact.
   - *Future Work*: Run demographic parity and equalized odds fairness audits using Fairlearn.
3. **Containerized Deployment & CI/CD**:
   - *Future Work*: Package the FastAPI backend and Streamlit dashboard into multi-stage `Dockerfile` and `docker-compose.yml` services orchestrated with PostgreSQL and Redis.

