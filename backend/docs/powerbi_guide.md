# Power BI Enterprise Dashboard Guide: Explainable Churn Prediction (XAI)

This guide documents the implementation of the Power BI reporting layer for the **Telco Customer Churn Prediction and Explainable AI** system.

---

## 🔌 1. PostgreSQL Connection Setup

### Direct Database Connection Steps
1. Open **Power BI Desktop**.
2. Click **Get Data** $\rightarrow$ **More...** $\rightarrow$ **Database** $\rightarrow$ **PostgreSQL database** $\rightarrow$ Click **Connect**.
3. In the connection dialog, enter:
   * **Server**: `localhost:5432` (or `127.0.0.1:5432`)
   * **Database**: `churn_db`
   * **Data Connectivity mode**: **Import** (recommended for best DAX calculation performance and interactivity) or **DirectQuery** for live operational tracking.
4. Enter credentials:
   * **User name**: `postgres` (or your configured PostgreSQL user)
   * **Password**: Your database password
5. In the **Navigator** window, expand `churn_db` and select the **5 Power BI-ready views**:
   * `vw_customer_risk`
   * `vw_churn_summary`
   * `vw_segment_risk`
   * `vw_high_risk_customers`
   * `vw_customer_shap`
6. Click **Load** (or **Transform Data** to inspect column data types).

### Fallback CSV Connection (No PostgreSQL Required)
If local PostgreSQL is unavailable or connector prerequisites (e.g. Npgsql / GAC driver) are missing:
1. In Power BI Desktop, click **Get Data** $\rightarrow$ **Text/CSV**.
2. Browse to the project's `backend/exports/` folder:
   * `backend/exports/vw_customer_risk.csv`
   * `backend/exports/vw_churn_summary.csv`
   * `backend/exports/vw_segment_risk.csv`
   * `backend/exports/vw_high_risk_customers.csv`
   * `backend/exports/vw_customer_shap.csv`
3. Click **Load** for each file.

---

## 🗄️ 2. Data Model Relationships

Configure the following relationships in the **Model View**:

| From Table | From Column | To Table | To Column | Cardinality | Cross filter direction |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `vw_customer_shap` | `customer_id` | `vw_customer_risk` | `customer_id` | Many to One ($* : 1$) | Single |
| `vw_high_risk_customers` | `customer_id` | `vw_customer_risk` | `customer_id` | One to One ($1 : 1$) | Both |

*Note: `vw_churn_summary` and `vw_segment_risk` are pre-aggregated summary tables and do not require relationships to the granular customer table.*

---

## 📐 3. DAX Measures Library

Create a new table named `_Measures` and add each measure below:

### Core Customer & Churn Counts
```dax
Total Customers = 
COUNTROWS(vw_customer_risk)
```

```dax
Actual Churn Count = 
CALCULATE(
    COUNTROWS(vw_customer_risk),
    vw_customer_risk[actual_churn] = "Yes"
)
```

```dax
Actual Churn Rate = 
DIVIDE(
    [Actual Churn Count],
    [Total Customers],
    0
)
```

```dax
Predicted Churners Count = 
CALCULATE(
    COUNTROWS(vw_customer_risk),
    vw_customer_risk[predicted_churn] = 1
)
```

```dax
Predicted Churn Rate = 
DIVIDE(
    [Predicted Churners Count],
    [Total Customers],
    0
)
```

### Risk Stratification & High-Risk KPIs
```dax
High Risk Customer Count = 
CALCULATE(
    COUNTROWS(vw_customer_risk),
    vw_customer_risk[risk_segment] = "High"
)
```

```dax
High Risk Churn Rate = 
DIVIDE(
    [High Risk Customer Count],
    [Total Customers],
    0
)
```

```dax
Medium Risk Customer Count = 
CALCULATE(
    COUNTROWS(vw_customer_risk),
    vw_customer_risk[risk_segment] = "Medium"
)
```

```dax
Low Risk Customer Count = 
CALCULATE(
    COUNTROWS(vw_customer_risk),
    vw_customer_risk[risk_segment] = "Low"
)
```

### Financial Exposure & Revenue at Risk
```dax
Total Monthly Revenue = 
SUM(vw_customer_risk[monthly_charges])
```

```dax
Monthly Revenue at Risk = 
CALCULATE(
    SUMX(
        vw_customer_risk,
        vw_customer_risk[monthly_charges] * vw_customer_risk[churn_probability]
    ),
    vw_customer_risk[risk_segment] = "High"
)
```

```dax
Annualized Revenue at Risk = 
[Monthly Revenue at Risk] * 12
```

```dax
Revenue at Risk % = 
DIVIDE(
    [Monthly Revenue at Risk],
    [Total Monthly Revenue],
    0
)
```

```dax
Average Churn Probability = 
AVERAGE(vw_customer_risk[churn_probability])
```

---

## 📊 4. Report Architecture: The 4 Business Pages

### Page 1: Executive Churn Overview
* **Purpose**: Macro-level visibility into customer portfolio risk, model predictions, and financial revenue exposure.
* **Top KPI Scorecards**:
  1. `Total Customers` (e.g. `7,043`)
  2. `Actual Churn Rate` (e.g. `26.5%`)
  3. `High-Risk Customers` (e.g. `1,540`)
  4. `Monthly Revenue at Risk` (e.g. `$118,520`)
* **Visuals**:
  * **Donut Chart**: Risk Segment breakdown (`High`, `Medium`, `Low` count from `vw_customer_risk[risk_segment]`).
  * **Histogram / Area Chart**: Churn probability score distribution across bins (`0.0 - 0.1`, `0.1 - 0.2`, ..., `0.9 - 1.0`).
  * **100% Stacked Bar Chart**: Actual Churn vs Model Predicted Churn by Contract tier.
* **Interactive Slicers**:
  * `Contract` (`Monthly`, `One year`, `Two year`)
  * `PaymentMethod` (`Manual`, `Bank transfer (automatic)`, `Credit card (automatic)`)
  * `InternetService` (`Fiber optic`, `DSL`, `No`)
  * `data_split` (`train`, `val`, `test`)

---

### Page 2: Customer Segments Risk Analysis
* **Purpose**: Cohort diagnostics to pinpoint friction points across tenure, pricing, and service tiers.
* **Visuals**:
  * **Heatmap / Matrix Visual** (using `vw_segment_risk`):
    * **Rows**: `contract`, `tenure_bin`
    * **Columns**: `internet_service`
    * **Values**: `churn_rate`, `avg_churn_probability`, `customer_count`
    * **Conditional Formatting**: Background color scale on `churn_rate` (Green $\rightarrow$ Yellow $\rightarrow$ Red).
  * **Clustered Column Chart**: Churn Rate by `payment_method` comparing `Manual` billing against automated payment methods.
  * **Scatter Plot**: `monthly_charges` (X-axis) vs `tenure` (Y-axis), bubble size = `churn_probability`, color = `risk_segment`.
* **Interactive Slicers**:
  * `tenure_bin` (`0-12m`, `13-24m`, `25-48m`, `49-60m`, `>60m`)
  * `SeniorCitizen` (`0`, `1`)
  * `Partner` & `Dependents` (`Yes`, `No`)

---

### Page 3: High-Risk Customers Priority Action List
* **Purpose**: Operational retention task queue for customer success teams to execute targeted interventions.
* **Visuals**:
  * **Detailed Customer Table** (from `vw_high_risk_customers`):
    * Columns: `customer_id`, `churn_probability` (formatted as %), `monthly_charges`, `tenure`, `contract`, `payment_method`, `internet_service`
    * Sorting: `churn_probability` DESC
  * **Top 10 Revenue-at-Risk Customers Bar Chart**:
    * X-axis: `Monthly Revenue at Risk` ($)
    * Y-axis: `customer_id`
* **Interactive Slicers**:
  * `risk_segment` (pre-filtered to `High`)
  * `Contract`
  * `Monthly Charges` Range Slider ($)
  * `Tenure` Range Slider (Months)

---

### Page 4: Customer Drill-Through with SHAP Feature Attributions
* **Purpose**: Deep-dive explanation for an individual customer selected from Page 1 or Page 3.
* **Configuration**:
  * Set **Drill-through field**: `vw_customer_risk[customer_id]`.
* **Visuals**:
  * **Customer Profile Card**: Displays `customer_id`, `tenure`, `contract`, `monthly_charges`, and `churn_probability`.
  * **SHAP Feature Impact Horizontal Bar Chart** (from `vw_customer_shap`):
    * Y-axis: `feature` (humanized name)
    * X-axis: `shap_value`
    * Data Colors: Conditional rule:
      * Positive SHAP ($> 0$, pushes towards Churn): Red (`#D32F2F`)
      * Negative SHAP ($< 0$, pushes towards Retention): Green (`#388E3C`)
  * **Prescribed Retention Playbook Card**: Table showing prioritized retention actions and evidence values.

---

## 🔄 5. Automated Data Refresh
* In Power BI Service, configure scheduled refresh via the **On-premises data gateway**.
* Refresh schedule: Run daily after the batch scoring script (`python backend/scripts/score_all_customers.py`) executes.

