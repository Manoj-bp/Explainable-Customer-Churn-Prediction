# Explainable Customer Churn Prediction Using Machine Learning and SHAP

An end-to-end Machine Learning and Explainable AI (XAI) system for predicting customer churn in telecommunications. Built with **Scikit-Learn**, **XGBoost**, **CatBoost**, **SHAP**, **LIME**, **FastAPI**, **PostgreSQL (SQLAlchemy)**, and **Streamlit**.

---

## 📌 Executive Summary & Architecture

Customer retention is crucial in telecommunications, where acquisition costs exceed retention costs by 5x. This project delivers an enterprise-ready pipeline that not only identifies high-risk churners with high recall (**85.4%** under proactive retention thresholds), but also explains **why** each customer is at risk using cooperative game theory (SHAP) and outputs **tailored retention actions**.

```
churn-xai/
├── data/
│   ├── raw/                  # Kaggle Telco Churn CSV (7,043 rows)
│   └── processed/            # Stratified Train (70%), Val (15%), Test (15%) parquets
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory Data Analysis & visual profiling
│   ├── 02_modeling.ipynb     # Model training, SMOTE benchmark, threshold tuning
│   └── 03_explainability.ipynb # SHAP beeswarm, waterfall, and LIME comparison
├── src/
│   ├── config.py             # Global settings, paths, seeds, feature definitions
│   ├── data_loader.py        # CSV ingestion & PostgreSQL/SQLite persistence
│   ├── features.py           # Domain feature engineering (tenure bins, charge ratios)
│   ├── preprocessing.py      # ColumnTransformer, imputation, anti-leakage pipeline
│   ├── train.py              # 5-fold CV, Class Weights vs SMOTE, Optuna tuning
│   ├── evaluate.py           # Evaluation curves (ROC, PR, Calibration, Thresholds)
│   ├── explain.py            # SHAP global/local, LIME, retention recommendation engine
│   ├── predict.py            # Inference engine with DB logging
│   └── database.py           # SQLAlchemy ORM models & connection pooling
├── api/
│   └── main.py               # Production FastAPI service (/health, /predict, /explain)
├── app/
│   └── streamlit_app.py      # 4-page interactive business dashboard
├── tests/                    # 12 automated unit tests across preprocessing, predict, API
├── models/                   # Serialized model, preprocessor, and benchmark tables
├── reports/figures/          # 20 publication-quality diagnostic & SHAP figures
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📊 Dataset & Exploratory Findings

- **Source**: Kaggle Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).
- **Volume**: 7,043 customers, 21 initial attributes.
- **Target Distribution**: Non-Churn: **5,174 (73.46%)** vs Churn: **1,869 (26.54%)** ($\sim 2.77:1$ class imbalance).
- **Known Quirks Handled**:
  - `TotalCharges`: Contained 11 rows with blank strings (`" "`). Inspection confirmed all 11 rows had `tenure == 0` (brand-new customers). Converted to numeric and imputed via training set median.
  - `SeniorCitizen`: Encoded as numeric 0/1; standardized alongside categorical flags.
  - `customerID`: Dropped from modeling feature space to avoid spurious memorization.

---

## 🛠️ Feature Engineering & Preprocessing

Custom Scikit-Learn compatible transformer (`TelcoFeatureEngineer`) engineered high-signal domain features:
1. **`tenure_bin`**: Discretized customer lifecycle into `0-12m`, `13-24m`, `25-48m`, `49-60m`, `>60m`.
2. **`charges_per_tenure`**: $\text{TotalCharges} / (\text{tenure} + 1.0)$ measuring historical spend velocity.
3. **`monthly_charge_ratio`**: Current monthly rate relative to historical average.
4. **`total_services_count`**: Cumulative active services subscribed (phone, lines, internet, streaming, tech support, online security).
5. **`has_partner_dependents`**: Binary household indicator.
6. **`is_automatic_payment`**: Automated billing indicator (Bank transfer / Credit card).
7. **`has_streaming_bundle`**: Combined Streaming TV + Streaming Movies indicator.

**Anti-Leakage Partitioning**:
- **Train (70%)**: 4,930 samples (Churn: 26.53%)
- **Validation (15%)**: 1,056 samples (Churn: 26.52%)
- **Test (15%)**: 1,057 samples (Churn: 26.58%)
- Transformations (imputation medians, standard scalers, one-hot categories) are fitted **strictly on the training partition**.

---

## 🏆 Model Benchmarking & Empirical Results

### Stratified 5-Fold Cross-Validation Benchmark (Actual Code Output)
*SMOTE was applied strictly inside each training fold using `imblearn.pipeline.Pipeline` to guarantee zero validation leakage.*

| Model | Imbalance Strategy | CV ROC-AUC | ROC-AUC Std | PR-AUC | F1-Score | Recall | Precision | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **Class Weights** | **0.8475** | **±0.0082** | **0.6693** | **0.6279** | 0.7783 | 0.5269 | 0.7570 |
| **CatBoost** | **Class Weights** | 0.8471 | ±0.0102 | 0.6662 | 0.6261 | 0.7813 | 0.5227 | 0.7529 |
| **Logistic Regression** | **Class Weights** | 0.8459 | ±0.0087 | 0.6656 | 0.6335 | **0.8073** | 0.5217 | 0.7505 |
| **Logistic Regression** | **SMOTE** | 0.8449 | ±0.0084 | 0.6646 | 0.6331 | 0.7943 | 0.5269 | 0.7554 |
| **Random Forest** | **SMOTE** | 0.8438 | ±0.0092 | 0.6641 | 0.6267 | 0.7179 | 0.5566 | 0.7817 |
| **CatBoost** | **SMOTE** | 0.8430 | ±0.0115 | 0.6608 | 0.6259 | 0.6414 | 0.6115 | 0.8028 |
| **XGBoost** | **Class Weights** | 0.8430 | ±0.0100 | 0.6649 | 0.6269 | 0.7836 | 0.5226 | 0.7533 |
| **XGBoost** | **SMOTE** | 0.8409 | ±0.0095 | 0.6578 | 0.6262 | 0.6682 | 0.5895 | 0.7937 |

> **Key Finding**: Cost-sensitive Class Weighting strictly outperformed SMOTE across all four algorithms. In tabular churn data with non-linear feature distributions, synthetic interpolation creates borderline artifacts that dilute decision boundaries.

### Optuna Hyperparameter Optimization
Best trial on Random Forest: `n_estimators=280`, `max_depth=9`, `min_samples_split=10`, `min_samples_leaf=6`, achieving **0.8481** CV ROC-AUC.

### Held-Out Test Set Performance (1,057 Samples)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 74.83% | 51.82% | 80.78% | 0.6315 | **0.8425** | 0.6625 | 0.1612 |
| **CatBoost** | 75.59% | 52.81% | 77.22% | 0.6272 | 0.8388 | **0.6629** | 0.1598 |
| **Random Forest (Tuned)**| **76.06%** | **53.50%** | 75.80% | 0.6274 | 0.8379 | 0.6613 | **0.1588** |
| **XGBoost** | 74.74% | 51.67% | 76.87% | 0.6178 | 0.8370 | 0.6605 | 0.1610 |

---

## 🎯 Decision Threshold Optimization

| Threshold Regime | Threshold Value | Recall | Precision | F1-Score | Strategic Use Case |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Default** | `0.50` | 75.80% | 53.52% | 0.6274 | Standard reporting |
| **F1-Optimal** | `0.48` | 77.58% | 53.04% | **0.6301** | Balanced operational triage |
| **Recall-Priority** | `0.36` | **85.41%** | 46.51% | 0.6023 | High-value retention campaigns (cost of losing customer >> cost of incentive) |

---

## 🔍 Model Explainability (SHAP & LIME)

### Top 5 Global Churn Drivers (SHAP Game-Theoretic Attribution)
1. **`Contract_Monthly` (+0.0740 mean |SHAP|)**: Monthly contracts lack long-term commitment, exhibiting higher churn rates (42.7%) compared to Two year contracts (2.8%).
2. **`InternetService_Fiber optic` (+0.0447 mean |SHAP|)**: Fiber users experience higher monthly rates and heightened sensitivity to speed interruptions.
3. **`tenure` (-0.0417 mean |SHAP|)**: Higher tenure strongly protects against churn. Customers beyond 24 months have established habitual usage.
4. **`Contract_Two year` (-0.0370 mean |SHAP|)**: Two-year lock-in significantly reduces churn (2.8% churn rate).
5. **`MonthlyCharges` (+0.0296 mean |SHAP|)**: High monthly price points create acute billing friction.

### Plain-Language Business Translation Engine
The system translates individual SHAP attributions into executive retention playbooks:
- *Monthly contract* $\rightarrow$ Offer 12-month contract renewal discount (15% bill credit for 6 months).
- *Short tenure (<12m)* $\rightarrow$ Enroll in white-glove onboarding and schedule a proactive check-in.
- *Fiber optic without TechSupport* $\rightarrow$ Complimentary 3-month TechSupport trial and router diagnostic.
- *Manual payment method* $\rightarrow$ Incentivize automatic bill pay with an account credit.

---

## 🚀 Quickstart & Run Instructions

### 1. Environment Setup
```bash
# Clone and enter directory
cd churn-xai

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Data Preprocessing & Splitting
```bash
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
*(All 12 unit tests covering preprocessing, feature engineering, prediction, and API schemas pass).*

### 7. Launch FastAPI REST Service
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- Endpoints:
  - `GET  /health` - System readiness and model metadata.
  - `POST /predict` - Churn probability and classification label.
  - `POST /explain` - Top SHAP feature contributions and retention recommendations.
  - `POST /predict/batch` - Multi-customer batch scoring.
  - `GET  /predictions/recent` - In-database audit history of scored customers.

### 8. Launch Streamlit Interactive Dashboard
```bash
streamlit run app/streamlit_app.py
```
Dashboard features:
1. **Executive Overview & EDA**: Churn distribution, contract breakdowns, tenure distributions, correlation matrices.
2. **Model Comparison & Thresholds**: CV leaderboard, test set comparison, live threshold slider, ROC/PR curves, reliability diagram.
3. **Single-Customer Risk Predictor**: Form with presets, live risk gauge, interactive SHAP waterfall bar chart, tailored retention action cards.
4. **Global Explainability**: SHAP beeswarm, bar importance, interaction plots, and LIME comparative breakdown.

---

## 📸 Generated Visualizations & Artifacts Section

All 20 publication figures are located in `reports/figures/`:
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

---

## ⚠️ Limitations & Future Work

1. **Concept Drift & Covariate Shift**:
   - Customer preferences and pricing competitive landscapes change over time.
   - *Future Work*: Integrate Evidently AI or Whylogs into the FastAPI pipeline to monitor population stability index (PSI) and feature drift against baseline distributions.
2. **Fairness & Algorithmic Bias**:
   - Features like `gender` and `SeniorCitizen` must be monitored for disparate impact.
   - *Future Work*: Run demographic parity and equalized odds fairness audits using Fairlearn.
3. **Containerized Deployment & CI/CD**:
   - *Future Work*: Package the FastAPI backend and Streamlit dashboard into multi-stage `Dockerfile` and `docker-compose.yml` services orchestrated with PostgreSQL and Redis.

