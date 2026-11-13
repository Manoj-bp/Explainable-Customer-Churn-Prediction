"""Interactive Streamlit Dashboard for Explainable Customer Churn Prediction.

Sections:
1. Executive Overview & EDA Insights
2. Model Benchmark, Threshold Tuning & Calibration
3. Real-Time Customer Churn Prediction & Local SHAP Waterfall
4. Global Feature Explainability (SHAP & LIME) and Retention Strategy
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import FIGURES_DIR, MODELS_DIR
from src.predict import get_predictor

# Streamlit Page Config
st.set_page_config(
    page_title="Explainable Churn Prediction (XAI)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 15px;
        border-left: 5px solid #2b5c8f;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .churn-badge-high {
        background-color: #ffebee;
        color: #c62828;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: bold;
    }
    .churn-badge-low {
        background-color: #e8f5e9;
        color: #2e7d32;
        padding: 4px 10px;
        border-radius: 4px;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_app_predictor():
    """Cache predictor instance."""
    return get_predictor()


@st.cache_data
def load_benchmark_data():
    """Load benchmark and evaluation data."""
    cv_path = MODELS_DIR / "cv_benchmark_results.csv"
    test_path = MODELS_DIR / "test_comparison_table.csv"
    eval_summary_path = MODELS_DIR / "evaluation_summary.json"

    cv_df = pd.read_csv(cv_path) if cv_path.exists() else pd.DataFrame()
    test_df = pd.read_csv(test_path) if test_path.exists() else pd.DataFrame()

    eval_summary = {}
    if eval_summary_path.exists():
        with open(eval_summary_path, "r") as f:
            eval_summary = json.load(f)

    return cv_df, test_df, eval_summary


predictor = load_app_predictor()
cv_benchmark_df, test_comparison_df, eval_summary = load_benchmark_data()

# Sidebar
st.sidebar.image("https://img.icons8.com/fluency/96/combo-chart.png", width=64)
st.sidebar.title("Telco Churn XAI")
st.sidebar.markdown(
    "**Explainable Machine Learning System**\n"
    "Customer churn risk scoring with SHAP & LIME interpretability."
)

active_page = st.sidebar.radio(
    "Navigation",
    [
        "1. Executive Overview & EDA",
        "2. Model Comparison & Thresholds",
        "3. Single-Customer Risk Predictor",
        "4. Global SHAP Explainability",
    ],
)

st.sidebar.divider()
st.sidebar.info(
    f"**Model in Service**: {type(predictor.model).__name__}\n\n"
    f"**F1-Optimal Threshold**: `{predictor.decision_threshold:.2f}`\n\n"
    f"**Encoded Feature Space**: `{len(predictor.preprocessor.feature_names_)}` features"
)

# -----------------------------------------------------------------------------
# PAGE 1: OVERVIEW & EDA
# -----------------------------------------------------------------------------
if active_page == "1. Executive Overview & EDA":
    st.title("📊 Telco Churn Executive Overview & EDA")
    st.markdown(
        "Exploratory profiling of the **7,043** customer dataset (WA_Fn-UseC_-Telco-Customer-Churn). "
        "Examines target churn distribution, account contracts, charges, and data quirks."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", "7,043", help="Raw dataset records")
    with col2:
        st.metric("Baseline Churn Rate", "26.54%", delta="-26.54%", delta_color="inverse")
    with col3:
        st.metric("Retention Rate", "73.46%", delta="+73.46%")
    with col4:
        st.metric("Data Quirks Handled", "11 Blanks", help="TotalCharges 0-tenure blank strings imputed")

    st.divider()

    st.subheader("Key Empirical Insights from Exploratory Analysis")
    eda_tab1, eda_tab2, eda_tab3 = st.tabs(["Churn Drivers", "Charges & Tenure", "Feature Correlations"])

    with eda_tab1:
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "01_churn_distribution.png"), caption="Target Imbalance (26.5% Churn vs 73.5% Retained)")
            st.image(str(FIGURES_DIR / "02_churn_by_contract.png"), caption="Contract Churn: Monthly (42.7%) vs Two year (2.8%)")
        with c2:
            st.image(str(FIGURES_DIR / "05_churn_by_internet_techsupport.png"), caption="Fiber Optic customers churn at highest rates without TechSupport")
            st.image(str(FIGURES_DIR / "06_churn_by_payment_method.png"), caption="Manual payment churn (34.7%) vs Automatic methods (15.2% - 16.7%)")

    with eda_tab2:
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "03_churn_by_tenure_distribution.png"), caption="Tenure KDE: New customers (<12 months) account for >50% of churn")
        with c2:
            st.image(str(FIGURES_DIR / "04_churn_by_charges.png"), caption="Monthly Charges Boxplot: Churners exhibit significantly higher monthly bills")

    with eda_tab3:
        st.image(str(FIGURES_DIR / "07_correlation_heatmap.png"), caption="Multivariate Correlation Matrix")


# -----------------------------------------------------------------------------
# PAGE 2: MODEL COMPARISON & THRESHOLDS
# -----------------------------------------------------------------------------
elif active_page == "2. Model Comparison & Thresholds":
    st.title("⚙️ Model Benchmarking, Thresholds & Calibration")
    st.markdown(
        "Empirical evaluation of **Logistic Regression**, **Random Forest**, **XGBoost**, and **CatBoost** "
        "under **Class Weights** versus **SMOTE** strategies (SMOTE strictly inside CV folds)."
    )

    st.subheader("1. Stratified 5-Fold Cross-Validation Leaderboard")
    if not cv_benchmark_df.empty:
        st.dataframe(
            cv_benchmark_df.style.highlight_max(
                subset=["ROC-AUC", "PR-AUC", "F1-Score", "Recall"], color="#e8f5e9"
            ).format(
                {
                    "ROC-AUC": "{:.4f}",
                    "ROC-AUC Std": "{:.4f}",
                    "PR-AUC": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "Recall": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Accuracy": "{:.4f}",
                }
            ),
            use_container_width=True,
        )
        st.caption("Key Insight: Cost-sensitive Class Weighting strictly outperformed synthetic oversampling (SMOTE) across all models.")

    st.divider()

    st.subheader("2. Test Set Performance Comparison")
    if not test_comparison_df.empty:
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.dataframe(test_comparison_df.round(4), use_container_width=True)
        with col_m2:
            fig_bar = px.bar(
                test_comparison_df,
                x="model",
                y="roc_auc",
                color="f1",
                title="Model ROC-AUC vs F1 on Unseen Test Partition",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    st.subheader("3. Decision Threshold Tuning & Trade-offs")
    col_th1, col_th2 = st.columns([1, 1])
    with col_th1:
        st.image(str(FIGURES_DIR / "08_threshold_tuning_curve.png"), caption="Precision-Recall-F1 Threshold Trade-off")
        st.markdown(
            "> **Business Threshold Rationale**:\n"
            "> At default threshold `0.50`, Recall is **75.8%**.\n"
            "> Tuning to `0.48` maximizes F1-score (**0.6301**).\n"
            "> For proactive customer retention campaigns where missing a churner costs 5x more than a false positive outreach, "
            "> the **Recall-Priority threshold (0.36)** captures **85.4%** of churners!"
        )
    with col_th2:
        st.image(str(FIGURES_DIR / "09_confusion_matrices.png"), caption="Confusion Matrix at Default (0.50) vs Optimal (0.48)")

    st.divider()

    st.subheader("4. ROC, PR, and Probability Calibration Curves")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(str(FIGURES_DIR / "10_roc_curves_comparison.png"), caption="ROC Curves (Test Partition)")
    with c2:
        st.image(str(FIGURES_DIR / "11_pr_curves_comparison.png"), caption="Precision-Recall Curves (Test Partition)")
    with c3:
        st.image(str(FIGURES_DIR / "12_calibration_curve.png"), caption="Reliability Diagram & Brier Score")


# -----------------------------------------------------------------------------
# PAGE 3: SINGLE-CUSTOMER PREDICTION & LOCAL SHAP
# -----------------------------------------------------------------------------
elif active_page == "3. Single-Customer Risk Predictor":
    st.title("🎯 Single-Customer Churn Risk & Explainability")
    st.markdown(
        "Enter customer demographic, service subscription, and billing attributes to predict churn probability, "
        "view local SHAP waterfall drivers, and receive tailored retention recommendations."
    )

    # Preset Selector
    preset = st.selectbox(
        "Quick Preset Customer Profile:",
        ["Custom Input", "High-Risk Customer (Fiber + Monthly)", "Low-Risk Loyal Customer (2-Year + AutoPay)"],
    )

    # Load categories from schema.json
    schema_path = MODELS_DIR / "schema.json"
    if schema_path.exists():
        with open(schema_path) as f:
            app_schema = json.load(f)
    else:
        app_schema = {}

    defaults = {
        "gender": "Female",
        "senior": 0,
        "partner": "No",
        "dependents": "No",
        "tenure": 2,
        "phone": "Yes",
        "multiple_lines": "No",
        "internet": "Fiber optic",
        "security": "No",
        "backup": "No",
        "protection": "No",
        "support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "contract": "Monthly",
        "paperless": "Yes",
        "payment": "Manual",
        "monthly": 92.50,
        "total": 185.00,
    }

    if preset == "Low-Risk Loyal Customer (2-Year + AutoPay)":
        defaults.update(
            {
                "senior": 0,
                "partner": "Yes",
                "dependents": "Yes",
                "tenure": 65,
                "multiple_lines": "Yes",
                "internet": "DSL",
                "security": "Yes",
                "backup": "Yes",
                "protection": "Yes",
                "support": "Yes",
                "contract": "Two year",
                "paperless": "No",
                "payment": "Bank transfer (automatic)",
                "monthly": 64.00,
                "total": 4160.00,
            }
        )

    with st.form("churn_prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 👤 Customer Demographics")
            gender_opts = app_schema.get("gender", ["Female", "Male"])
            gender = st.selectbox("Gender", gender_opts, index=gender_opts.index(defaults["gender"]) if defaults["gender"] in gender_opts else 0)
            senior = st.selectbox("Senior Citizen", [0, 1], index=defaults["senior"])
            partner_opts = app_schema.get("Partner", ["No", "Yes"])
            partner = st.selectbox("Partner", partner_opts, index=partner_opts.index(defaults["partner"]) if defaults["partner"] in partner_opts else 0)
            dep_opts = app_schema.get("Dependents", ["No", "Yes"])
            dependents = st.selectbox("Dependents", dep_opts, index=dep_opts.index(defaults["dependents"]) if defaults["dependents"] in dep_opts else 0)
            tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=int(defaults["tenure"]))

        with col2:
            st.markdown("##### 🌐 Services Subscribed")
            phone_opts = app_schema.get("PhoneService", ["No", "Yes"])
            phone = st.selectbox("Phone Service", phone_opts, index=phone_opts.index(defaults["phone"]) if defaults["phone"] in phone_opts else 0)
            lines_opts = app_schema.get("MultipleLines", ["No", "Yes"])
            lines = st.selectbox("Multiple Lines", lines_opts, index=lines_opts.index(defaults["multiple_lines"]) if defaults["multiple_lines"] in lines_opts else 0)
            internet_opts = app_schema.get("InternetService", ["DSL", "Fiber optic", "No"])
            internet = st.selectbox("Internet Service", internet_opts, index=internet_opts.index(defaults["internet"]) if defaults["internet"] in internet_opts else 0)
            sec_opts = app_schema.get("OnlineSecurity", ["No", "Yes"])
            security = st.selectbox("Online Security", sec_opts, index=sec_opts.index(defaults["security"]) if defaults["security"] in sec_opts else 0)
            backup_opts = app_schema.get("OnlineBackup", ["No", "Yes"])
            backup = st.selectbox("Online Backup", backup_opts, index=backup_opts.index(defaults["backup"]) if defaults["backup"] in backup_opts else 0)
            prot_opts = app_schema.get("DeviceProtection", ["No", "Yes"])
            protection = st.selectbox("Device Protection", prot_opts, index=prot_opts.index(defaults["protection"]) if defaults["protection"] in prot_opts else 0)
            supp_opts = app_schema.get("TechSupport", ["No", "Yes"])
            support = st.selectbox("Tech Support", supp_opts, index=supp_opts.index(defaults["support"]) if defaults["support"] in supp_opts else 0)

        with col3:
            st.markdown("##### 💳 Contract & Billing")
            tv_opts = app_schema.get("StreamingTV", ["No", "Yes"])
            tv = st.selectbox("Streaming TV", tv_opts, index=tv_opts.index(defaults["streaming_tv"]) if defaults["streaming_tv"] in tv_opts else 0)
            movies_opts = app_schema.get("StreamingMovies", ["No", "Yes"])
            movies = st.selectbox("Streaming Movies", movies_opts, index=movies_opts.index(defaults["streaming_movies"]) if defaults["streaming_movies"] in movies_opts else 0)
            contract_opts = app_schema.get("Contract", ["Monthly", "One year", "Two year"])
            contract = st.selectbox("Contract Type", contract_opts, index=contract_opts.index(defaults["contract"]) if defaults["contract"] in contract_opts else 0)
            paperless_opts = app_schema.get("PaperlessBilling", ["No", "Yes"])
            paperless = st.selectbox("Paperless Billing", paperless_opts, index=paperless_opts.index(defaults["paperless"]) if defaults["paperless"] in paperless_opts else 0)
            payment_opts = app_schema.get("PaymentMethod", ["Bank transfer (automatic)", "Credit card (automatic)", "Manual"])
            payment = st.selectbox("Payment Method", payment_opts, index=payment_opts.index(defaults["payment"]) if defaults["payment"] in payment_opts else 0)
            monthly = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=float(defaults["monthly"]))
            total = st.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(defaults["total"]))

        threshold_slider = st.slider("Decision Threshold Override", min_value=0.10, max_value=0.90, value=float(predictor.decision_threshold), step=0.02)
        submitted = st.form_submit_button("⚡ Predict Churn Risk & Generate SHAP Explanation", use_container_width=True)

    if submitted:
        customer_dict = {
            "customerID": "DASH-PRED-USER",
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": lines,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        with st.spinner("Analyzing customer risk profile & calculating SHAP attributions..."):
            res = predictor.predict_single(customer_dict, threshold=threshold_slider, include_shap=True)

        st.subheader("Inference Result")
        r1, r2, r3, r4 = st.columns(4)

        prob = res["churn_probability"]
        label = res["prediction_label"]
        tier = res["risk_tier"]

        with r1:
            st.metric("Churn Probability", f"{prob:.1%}")
        with r2:
            st.metric("Predicted Status", label)
        with r3:
            st.metric("Risk Tier", tier)
        with r4:
            st.metric("Threshold Applied", f"{res['decision_threshold']:.2f}")

        # Gauge Chart
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Churn Risk Score (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#d95f02" if prob >= threshold_slider else "#2b5c8f"},
                    "steps": [
                        {"range": [0, 40], "color": "#e8f5e9"},
                        {"range": [40, 70], "color": "#fff3e0"},
                        {"range": [70, 100], "color": "#ffebee"},
                    ],
                    "threshold": {
                        "line": {"color": "red", "width": 4},
                        "thickness": 0.75,
                        "value": threshold_slider * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(height=260, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)

        # Local SHAP Breakdown
        st.subheader("Local SHAP Feature Contributions")
        shap_items = res.get("top_shap_contributions", [])
        if shap_items:
            df_local_shap = pd.DataFrame(shap_items)
            df_local_shap["Direction"] = df_local_shap["shap_value"].apply(lambda v: "Increases Churn" if v > 0 else "Reduces Churn")
            df_local_shap["Color"] = df_local_shap["shap_value"].apply(lambda v: "#d95f02" if v > 0 else "#2b5c8f")

            fig_shap = px.bar(
                df_local_shap,
                x="shap_value",
                y="feature",
                orientation="h",
                color="Direction",
                color_discrete_map={"Increases Churn": "#d95f02", "Reduces Churn": "#2b5c8f"},
                title="Local Feature Attribution on Churn Probability (SHAP)",
            )
            fig_shap.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_shap, use_container_width=True)

        # Business Retention Advice
        st.subheader("💡 Tailored Retention Strategy")
        c_adv1, c_adv2 = st.columns(2)
        with c_adv1:
            st.markdown("##### ⚠️ Top Churn Drivers Identified")
            drivers = res.get("business_drivers", [])
            if drivers:
                for d in drivers:
                    st.write(f"- {d}")
            else:
                st.write("- Account exhibits healthy retention markers across tenure and contract type.")

        with c_adv2:
            st.markdown("##### 🎯 Recommended Retention Tactics")
            actions = res.get("retention_recommendations", [])
            if actions:
                for a in actions:
                    st.success(f"**Action**: {a}")
            else:
                st.info("Customer has low risk. Maintain standard relationship engagement.")


# -----------------------------------------------------------------------------
# PAGE 4: GLOBAL EXPLAINABILITY
# -----------------------------------------------------------------------------
elif active_page == "4. Global SHAP Explainability":
    st.title("🌐 Global Feature Explainability & Business Strategy")
    st.markdown(
        "SHAP (SHapley Additive exPlanations) unified game-theoretic feature attribution "
        "and LIME local surrogate comparison across the customer base."
    )

    t1, t2, t3 = st.tabs(["Global Summary & Importance", "Feature Interactions", "LIME vs SHAP"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES_DIR / "13_shap_global_beeswarm.png"), caption="SHAP Summary Beeswarm Plot (Top 15 Features)")
        with c2:
            st.image(str(FIGURES_DIR / "14_shap_global_bar_importance.png"), caption="Mean |SHAP Value| Feature Importance")

    with t2:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(str(FIGURES_DIR / "15_shap_dependence_tenure.png"), caption="Tenure vs SHAP Impact")
        with c2:
            st.image(str(FIGURES_DIR / "16_shap_dependence_monthlycharges.png"), caption="MonthlyCharges vs SHAP Impact")
        with c3:
            st.image(str(FIGURES_DIR / "17_shap_dependence_contract.png"), caption="Charges Per Tenure vs SHAP Impact")

    with t3:
        st.subheader("LIME Local Surrogate Explanation (Sample Customer #112)")
        st.image(str(FIGURES_DIR / "20_lime_explanation_high_risk.png"), caption="LIME Feature Weights Comparison")
        st.markdown(
            "> **SHAP vs LIME Comparative Analysis**:\n"
            "> - **SHAP**: Computes exact Shapley values providing consistency and local accuracy grounded in cooperative game theory.\n"
            "> - **LIME**: Trains a local linear surrogate model around the perturbed instance; fast and intuitive, though prone to perturbation sampling variance.\n"
            "> - **Consensus**: Both frameworks agree that **Monthly Contract**, **Fiber Optic Internet**, and **High Monthly Charges** are the dominant churn accelerators."
        )

    st.divider()

    st.subheader("Executive Retention Playbook for Operations & Marketing")
    st.markdown(
        """
        | Priority Factor | Observed Impact in Training Data | Recommended Strategic Action |
        | :--- | :--- | :--- |
        | **Contract Type** | Monthly contracts churn at **42.7%** vs **2.8%** for Two-year contracts | Introduce targeted 1-year or 2-year contract renewal incentive. |
        | **Onboarding Vulnerability** | First 12 months tenure account for >50% of churn events | White-glove welcome sequences and 30-day proactive check-in. |
        | **Fiber Optic + Support** | Fiber users without TechSupport churn at elevated rates | Bundle TechSupport with fiber packages. |
        | **Payment Method** | Manual payment churn is **34.7%** vs **15.2% - 16.7%** for automatic payments | Incentivize enrollment in automatic bank/credit card payment debit. |
        """
    )
