"""Streamlit Dashboard for Explainable Customer Churn Prediction.

Architecture:
- Calls FastAPI backend service (http://127.0.0.1:8000) for all predictions and explanations.
- Reads model benchmark artifacts from backend/models/*.json and *.csv.
- Dropdowns locked to valid training categories from backend/models/schema.json.
- No external image URLs.
- Static EDA moved to Power BI.

Pages:
1. Model Performance
2. Live Customer Prediction
3. Explainable AI (SHAP & LIME)
4. Prediction History
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# Setup paths
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(BACKEND_DIR))

from frontend.settings import get_api_base_url
from src.config import FIGURES_DIR, MODELS_DIR

API_BASE_URL = get_api_base_url()

# Streamlit Page Config
st.set_page_config(
    page_title="ChurnSense – Customer Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8fafc;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        margin-bottom: 12px;
    }
    .result-card {
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.06);
        margin-bottom: 16px;
    }
    .result-card-high {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
    }
    .result-card-medium {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
    }
    .result-card-low {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
    }
    .badge-high {
        background-color: #fee2e2;
        color: #b91c1c;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 13px;
        border: 1px solid #fca5a5;
    }
    .badge-medium {
        background-color: #fef3c7;
        color: #b45309;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 13px;
        border: 1px solid #fcd34d;
    }
    .badge-low {
        background-color: #dcfce7;
        color: #15803d;
        padding: 4px 12px;
        border-radius: 9999px;
        font-weight: 700;
        font-size: 13px;
        border: 1px solid #86efac;
    }
    .action-card {
        background-color: #f0fdf4;
        border-left: 4px solid #16a34a;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }
    div.stButton > button {
        background-color: #0f172a !important;
        color: #ffffff !important;
        border-radius: 9999px !important;
        font-weight: 600 !important;
        border: none !important;
        padding: 8px 24px !important;
        transition: all 0.2s ease-in-out !important;
    }
    div.stButton > button:hover {
        background-color: #1e293b !important;
        color: #ffffff !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.25) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_schema():
    """Load allowed categories from backend/models/schema.json."""
    schema_path = MODELS_DIR / "schema.json"
    if schema_path.exists():
        with open(schema_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def load_models_metadata():
    """Load benchmark and evaluation data from backend/models/*.json and CSV files."""
    eval_path = MODELS_DIR / "evaluation_summary.json"
    tuning_path = MODELS_DIR / "tuning_results.json"
    training_path = MODELS_DIR / "training_summary.json"
    thresholds_path = MODELS_DIR / "thresholds.json"
    cv_table_path = MODELS_DIR / "cv_benchmark_results.csv"
    test_table_path = MODELS_DIR / "test_comparison_table.csv"
    explain_path = MODELS_DIR / "explainability_summary.json"

    data = {}
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            data["evaluation"] = json.load(f)
    if tuning_path.exists():
        with open(tuning_path, "r", encoding="utf-8") as f:
            data["tuning"] = json.load(f)
    if training_path.exists():
        with open(training_path, "r", encoding="utf-8") as f:
            data["training"] = json.load(f)
    if thresholds_path.exists():
        with open(thresholds_path, "r", encoding="utf-8") as f:
            data["thresholds"] = json.load(f)
    if explain_path.exists():
        with open(explain_path, "r", encoding="utf-8") as f:
            data["explainability"] = json.load(f)

    data["cv_table"] = pd.read_csv(cv_table_path) if cv_table_path.exists() else pd.DataFrame()
    data["test_table"] = pd.read_csv(test_table_path) if test_table_path.exists() else pd.DataFrame()

    return data


SCHEMA = load_schema()
META = load_models_metadata()


# Helper: Check API Health
def check_api_health() -> Dict[str, Any]:
    try:
        resp = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return {}


API_HEALTH = check_api_health()

# Sidebar: Project Logo & Branding
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"
if LOGO_PATH.exists():
    st.sidebar.image(str(LOGO_PATH), use_container_width=True)
else:
    st.sidebar.title("ChurnSense")

st.sidebar.markdown("<p style='text-align: center; color: #475569; font-size: 13px; font-weight: 600; margin-top: -10px;'>Customer Intelligence Platform</p>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #0284c7; font-size: 12px; font-weight: 500; margin-top: -12px;'>Predict • Explain • Retain</p>", unsafe_allow_html=True)

if API_HEALTH:
    st.sidebar.success(f"● FastAPI Online ({API_HEALTH.get('model_name', 'Active')})")
else:
    st.sidebar.warning("○ FastAPI Offline (`uvicorn api.main:app`)")

st.sidebar.markdown("---")

# Navigation radio with label removed
page = st.sidebar.radio(
    "",
    [
        "1. Model Performance",
        "2. Live Customer Prediction",
        "3. Explainable AI",
        "4. Prediction History",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.caption("ChurnSense ML System | Local Deployment")


# ---------------------------------------------------------------------------
# PAGE 1: MODEL PERFORMANCE
# ---------------------------------------------------------------------------
if page == "1. Model Performance":
    st.title("🏆 Model Performance & Evaluation Leaderboard")
    st.markdown(
        "Candidate models tuned via 5-fold cross-validation with Optuna. "
        "Evaluated on held-out test data (1,057 samples) once after a priori selection."
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Selected Model", "Random Forest", "Optuna Tuned")
    with col2:
        st.metric("ROC-AUC (Test)", "0.8380", "±0.0096 CV std")
    with col3:
        st.metric("Top Decile Lift", "2.72x", "Base Churn: 26.6%")
    with col4:
        st.metric("Precision @ 100", "74.0%", "Top 100 High-Risk")

    st.markdown("---")

    st.subheader("1. Candidate Models Benchmark Comparison (Test Set)")
    if not META["test_table"].empty:
        st.dataframe(META["test_table"].style.highlight_max(axis=0, color="#d4edda"), use_container_width=True)
    else:
        st.info("Test comparison table not found.")

    st.subheader("2. Stratified 5-Fold Cross-Validation Leaderboard (SMOTE vs Class Weights)")
    if not META["cv_table"].empty:
        st.dataframe(META["cv_table"], use_container_width=True)
    else:
        st.info("CV benchmark results table not found.")

    st.markdown("---")
    st.subheader("3. Validation-Tuned Decision Thresholds")
    st.markdown("Intervention thresholds optimized strictly on validation data to prevent test leakage.")

    eval_dict = META.get("evaluation", {})
    th_metrics = eval_dict.get("test_metrics_by_threshold", {})

    if th_metrics:
        th_rows = []
        for regime, metrics in th_metrics.items():
            ranking = metrics.get("ranking_metrics", {})
            th_rows.append(
                {
                    "Threshold Regime": regime,
                    "Threshold Cutoff": metrics.get("threshold"),
                    "Recall": f"{metrics.get('recall', 0):.1%}",
                    "Precision": f"{metrics.get('precision', 0):.1%}",
                    "F1 Score": f"{metrics.get('f1', 0):.4f}",
                    "Accuracy": f"{metrics.get('accuracy', 0):.1%}",
                    "Net Savings ($)": f"${metrics.get('net_retention_savings_usd', 0):,.0f}",
                    "Top Decile Lift": f"{ranking.get('lift_top_decile', 0):.2f}x",
                    "Precision @ 100": f"{ranking.get('precision_at_100', 0):.1%}",
                }
            )
        st.dataframe(pd.DataFrame(th_rows), use_container_width=True)

    # Diagnostic Curves
    st.markdown("---")
    st.subheader("4. Performance Visualizations")
    c1, c2 = st.columns(2)
    with c1:
        roc_img = FIGURES_DIR / "10_roc_curves_comparison.png"
        if roc_img.exists():
            st.image(str(roc_img), caption="Comparative ROC Curves", use_container_width=True)
    with c2:
        pr_img = FIGURES_DIR / "11_pr_curves_comparison.png"
        if pr_img.exists():
            st.image(str(pr_img), caption="Precision-Recall Curves", use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        calib_img = FIGURES_DIR / "12_calibration_curve.png"
        if calib_img.exists():
            st.image(str(calib_img), caption="Probability Calibration & Brier Score", use_container_width=True)
    with c4:
        cm_img = FIGURES_DIR / "09_confusion_matrices.png"
        if cm_img.exists():
            st.image(str(cm_img), caption="Confusion Matrices across Thresholds", use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 2: LIVE CUSTOMER PREDICTION (CUSTOMER ID-BASED INTELLIGENCE)
# ---------------------------------------------------------------------------
elif page == "2. Live Customer Prediction":
    # 1. Header with Status Badge
    hdr_col1, hdr_col2 = st.columns([3, 1])
    with hdr_col1:
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 2px;">
                <span style="font-size: 24px; font-weight: 800; color: #1e3a8a;">ChurnSense</span>
                <span style="background: #e0f2fe; color: #0284c7; padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 600;">Customer Intelligence Platform</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hdr_col2:
        if API_HEALTH:
            st.markdown(
                '<div style="text-align: right; padding-top: 6px;"><span style="background: #dcfce7; color: #15803d; padding: 4px 12px; border-radius: 14px; font-weight: 600; font-size: 13px; border: 1px solid #86efac;">● API Connected</span></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="text-align: right; padding-top: 6px;"><span style="background: #fee2e2; color: #b91c1c; padding: 4px 12px; border-radius: 14px; font-weight: 600; font-size: 13px; border: 1px solid #fca5a5;">○ API Offline</span></div>',
                unsafe_allow_html=True,
            )

    st.title("Customer Churn Prediction")
    st.markdown(
        "Enter an existing customer ID to analyze churn risk, understand the reasons behind customer risk, "
        "and discover possible retention strategies."
    )

    # 2. Customer Search Section
    st.markdown("---")
    s_col1, s_col2 = st.columns([4, 1.2])
    with s_col1:
        customer_id_query = st.text_input(
            "Customer ID",
            value=st.session_state.get("last_searched_id", "0002-ORFBO"),
            placeholder="e.g. 0002-ORFBO, 0003-MKNFE, 7590-VHVEG, CUST-8801",
            help="Enter a unique Customer ID stored in the PostgreSQL database.",
        )
    with s_col2:
        st.write("")
        st.write("")
        analyze_btn = st.button("🔍 Analyze Customer", type="primary", use_container_width=True)

    # Execute Customer Analysis via FastAPI
    if analyze_btn and customer_id_query.strip():
        clean_id = customer_id_query.strip()
        st.session_state["last_searched_id"] = clean_id
        with st.spinner(f"Retrieving customer record & scoring churn risk via FastAPI..."):
            try:
                resp = requests.post(f"{API_BASE_URL}/predict/{clean_id}", timeout=10.0)
                if resp.status_code == 200:
                    st.session_state["analyzed_prediction"] = resp.json()
                    st.session_state["search_error"] = None
                elif resp.status_code == 404:
                    st.session_state["analyzed_prediction"] = None
                    st.session_state["search_error"] = (
                        "Customer ID not found. Please verify the ID or add a new customer profile."
                    )
                else:
                    st.session_state["analyzed_prediction"] = None
                    st.session_state["search_error"] = f"API Error ({resp.status_code}): {resp.text}"
            except Exception as exc:
                st.session_state["analyzed_prediction"] = None
                st.session_state["search_error"] = f"Could not connect to FastAPI at {API_BASE_URL}: {exc}"

    # Display Search Error if any
    if st.session_state.get("search_error"):
        st.warning(f"⚠️ {st.session_state['search_error']}")

    # Render Prediction & Intelligence if available
    analyzed_data = st.session_state.get("analyzed_prediction")
    if analyzed_data:
        profile = analyzed_data.get("customer_profile", {})
        proba = analyzed_data["churn_probability"]
        risk_seg = analyzed_data["risk_segment"]
        threshold = analyzed_data["decision_threshold"]
        pred_label = analyzed_data.get("prediction_label", "Retained")
        is_churn = analyzed_data.get("churn_prediction", 0) == 1

        # A. Basic Customer Information Card (Fetched from DB)
        if profile:
            st.markdown(
                f"""
                <div style="background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 20px; margin-top: 10px; margin-bottom: 20px;">
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 14px;">
                        <div><span style="color: #64748b; font-size: 11px; text-transform: uppercase; font-weight: 700;">Customer ID</span><div style="font-size: 15px; font-weight: 700; color: #0f172a;">{analyzed_data.get('customer_id')}</div></div>
                        <div><span style="color: #64748b; font-size: 11px; text-transform: uppercase; font-weight: 700;">Tenure</span><div style="font-size: 15px; font-weight: 700; color: #0f172a;">{profile.get('tenure', 'N/A')} months</div></div>
                        <div><span style="color: #64748b; font-size: 11px; text-transform: uppercase; font-weight: 700;">Contract</span><div style="font-size: 15px; font-weight: 700; color: #0f172a;">{profile.get('contract', 'N/A')}</div></div>
                        <div><span style="color: #64748b; font-size: 11px; text-transform: uppercase; font-weight: 700;">Internet</span><div style="font-size: 15px; font-weight: 700; color: #0f172a;">{profile.get('internet_service', 'N/A')}</div></div>
                        <div><span style="color: #64748b; font-size: 11px; text-transform: uppercase; font-weight: 700;">Monthly Charges</span><div style="font-size: 15px; font-weight: 700; color: #0f172a;">${float(profile.get('monthly_charges', 0)):.2f}</div></div>
                        <div><span style="color: #64748b; font-size: 11px; text-transform: uppercase; font-weight: 700;">Payment Method</span><div style="font-size: 15px; font-weight: 700; color: #0f172a;">{profile.get('payment_method', 'N/A')}</div></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # B. Prediction Result Section
        res_hdr_c1, res_hdr_c2 = st.columns([3, 1])
        with res_hdr_c1:
            st.subheader("Prediction Result")
        with res_hdr_c2:
            badge_class = "badge-high" if risk_seg == "High" else "badge-medium" if risk_seg == "Medium" else "badge-low"
            st.markdown(f"<div style='text-align: right; padding-top: 10px;'><span class='{badge_class}'>{risk_seg} Risk</span></div>", unsafe_allow_html=True)

        res_c1, res_c2 = st.columns([1.5, 1])
        with res_c1:
            # Result Metric Cards
            card_class = "result-card-high" if risk_seg == "High" else "result-card-medium" if risk_seg == "Medium" else "result-card-low"
            prob_color = "#dc2626" if risk_seg == "High" else "#d97706" if risk_seg == "Medium" else "#16a34a"
            status_desc = "Likely to churn" if is_churn else "Likely to retain"

            sub_c1, sub_c2 = st.columns(2)
            with sub_c1:
                st.markdown(
                    f"""
                    <div class="result-card {card_class}">
                        <div style="font-size: 12px; color: #64748b; font-weight: 700; text-transform: uppercase;">Churn Probability</div>
                        <div style="font-size: 38px; font-weight: 800; color: {prob_color}; margin-top: 4px;">{proba:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with sub_c2:
                st.markdown(
                    f"""
                    <div class="result-card {card_class}">
                        <div style="font-size: 12px; color: #64748b; font-weight: 700; text-transform: uppercase;">Prediction</div>
                        <div style="font-size: 26px; font-weight: 800; color: #0f172a; margin-top: 12px;">{status_desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Metadata details row
            st.markdown(
                f"""
                <div style="display: flex; gap: 15px; font-size: 13px; color: #475569; padding: 4px 6px;">
                    <div><strong>Applied Cutoff:</strong> {threshold:.2f} (F1-optimal)</div>
                    <div>•</div>
                    <div><strong>Model:</strong> {analyzed_data.get('model_version', 'RandomForest-v2.0')}</div>
                    <div>•</div>
                    <div><strong>Audit Status:</strong> Logged to DB</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with res_c2:
            # Probability Gauge
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={"suffix": "%", "font": {"size": 26, "color": prob_color}},
                    title={"text": "Churn Risk Index", "font": {"size": 13, "color": "#475569"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickwidth": 1},
                        "bar": {"color": prob_color, "thickness": 0.25},
                        "steps": [
                            {"range": [0, threshold * 100], "color": "#f0fdf4"},
                            {"range": [threshold * 100, 70], "color": "#fffbeb"},
                            {"range": [70, 100], "color": "#fef2f2"},
                        ],
                        "threshold": {
                            "line": {"color": "#0f172a", "width": 3},
                            "thickness": 0.8,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            fig_gauge.update_layout(height=200, margin=dict(l=15, r=15, t=25, b=15))
            st.plotly_chart(fig_gauge, use_container_width=True)

        # C. Why Is This Customer at Risk? (SHAP Feature Attributions)
        st.markdown("---")
        st.subheader("Why is this customer at risk?")
        st.caption("Illustrative reasons only – actual reasons must come from the model's SHAP output.")

        shap_features = analyzed_data.get("top_shap_features", [])
        if shap_features:
            max_abs_shap = max([abs(item.get("shap_value", 0.001)) for item in shap_features] + [0.001])

            for item in shap_features[:4]:
                feat_name = item.get("feature", "Risk Factor")
                val_str = item.get("value", "")
                s_val = item.get("shap_value", 0.0)
                abs_val = abs(s_val)

                # Determine relative influence and bar width
                rel_ratio = min(max(abs_val / max_abs_shap, 0.25), 1.0)
                width_pct = int(rel_ratio * 92)

                if abs_val >= 0.045:
                    inf_label = "High influence"
                elif abs_val >= 0.02:
                    inf_label = "Moderate influence"
                else:
                    inf_label = "Low influence"

                bar_color = "#2563eb" if s_val > 0 else "#059669"
                impact_text = f"Increases risk (+{s_val:.3f})" if s_val > 0 else f"Protective (-{abs(s_val):.3f})"

                st.markdown(
                    f"""
                    <div style="margin-bottom: 18px;">
                        <div style="display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 6px;">
                            <div>
                                <span style="font-weight: 700; font-size: 15px; color: #0f172a;">{feat_name}</span>
                                <span style="color: #64748b; font-size: 13px; margin-left: 6px;">(Value: {val_str})</span>
                            </div>
                            <span style="font-size: 13px; color: #64748b; font-weight: 500;">{inf_label}</span>
                        </div>
                        <div style="background-color: #f1f5f9; border-radius: 9999px; height: 8px; width: 100%; overflow: hidden;">
                            <div style="background-color: {bar_color}; height: 100%; width: {width_pct}%; border-radius: 9999px;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("SHAP feature attributions not generated for this inference.")

        # D. Recommended Actions (Mint Green Container Matching Reference Image)
        st.markdown("<h3 style='margin-top: 25px;'>Recommended Actions</h3>", unsafe_allow_html=True)
        recommendations = analyzed_data.get("recommendations", [])
        if recommendations:
            rec_items_html = ""
            for rec in recommendations:
                pri = rec.get("priority", "Medium")
                pri_badge = f"<span style='font-size: 11px; font-weight: 700; color: #047857; background: #a7f3d0; padding: 2px 8px; border-radius: 8px; margin-left: 8px;'>{pri}</span>"
                rec_items_html += f"""
                <div style="display: flex; align-items: flex-start; gap: 10px; margin-bottom: 14px;">
                    <span style="color: #059669; font-size: 18px; font-weight: 800; line-height: 1.2;">✓</span>
                    <div>
                        <div style="font-weight: 600; color: #065f46; font-size: 15px;">
                            {rec.get('action')} {pri_badge}
                        </div>
                        <div style="font-size: 12px; color: #047857; margin-top: 2px;">
                            <strong>Risk factor:</strong> {rec.get('risk_factor')} | <strong>Evidence:</strong> {rec.get('evidence_value')}
                        </div>
                    </div>
                </div>
                """

            st.markdown(
                f"""
                <div style="background-color: #ecfdf5; border: 1px solid #a7f3d0; border-radius: 12px; padding: 18px 22px; margin-top: 10px; margin-bottom: 20px;">
                    {rec_items_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No immediate high-priority intervention triggers detected for this account.")

        st.markdown(
            """
            <div style="margin-top: 20px; margin-bottom: 25px; text-align: center; color: #94a3b8; font-size: 12px;">
                <span>Illustrative UI preview derived from actual model outputs.</span>
                <div style="margin-top: 4px; font-size: 18px;">↓</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # E. Expandable LIME Explanation
        with st.expander("🔬 Explore LIME Explanation", expanded=False):
            st.markdown(
                "*LIME (Local Interpretable Model-agnostic Explanations) builds a local linear surrogate model "
                "around this customer's exact features to explain the model's decision boundary.*"
            )
            lime_records = analyzed_data.get("lime_explanation", [])
            if lime_records:
                df_lime = pd.DataFrame(lime_records)
                df_lime.columns = ["Local Feature Rule", "Weight (Contribution)"]
                st.dataframe(df_lime.style.format({"Weight (Contribution)": "{:+.4f}"}), use_container_width=True)
            else:
                st.info("LIME local explanation is not available for this record.")

        # F. Expandable Complete Customer Profile
        with st.expander("📋 View Complete Customer Profile", expanded=False):
            if profile:
                profile_rows = [
                    {"Feature / Column": k.replace("_", " ").title(), "Stored Value": str(v)}
                    for k, v in profile.items()
                ]
                st.dataframe(pd.DataFrame(profile_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Customer profile attributes not available.")

    # G. Secondary Section: Add New Customer / Manual Prediction
    st.markdown("---")
    with st.expander("➕ Add New Customer / Manual Prediction", expanded=False):
        st.markdown(
            "Use this form to test a new or prospective customer not yet registered in the database. "
            "All categories are strictly checked against `backend/models/schema.json`."
        )

        with st.form("manual_customer_prediction_form"):
            st.subheader("Account & Demographics")
            r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
            with r1_c1:
                man_customer_id = st.text_input("Customer ID", value="PROSPECT-01")
            with r1_c2:
                man_gender = st.selectbox("Gender", options=SCHEMA.get("gender", ["Female", "Male"]))
            with r1_c3:
                man_senior = st.selectbox("Senior Citizen", options=SCHEMA.get("SeniorCitizen", ["0", "1"]))
            with r1_c4:
                man_tenure = st.number_input("Tenure (Months)", min_value=0.0, max_value=72.0, value=2.0, step=1.0)

            r2_c1, r2_c2 = st.columns(2)
            with r2_c1:
                man_partner = st.selectbox("Partner", options=SCHEMA.get("Partner", ["No", "Yes"]))
            with r2_c2:
                man_dependents = st.selectbox("Dependents", options=SCHEMA.get("Dependents", ["No", "Yes"]))

            st.subheader("Services & Subscriptions")
            r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
            with r3_c1:
                man_phone = st.selectbox("Phone Service", options=SCHEMA.get("PhoneService", ["Yes", "No"]))
            with r3_c2:
                man_lines = st.selectbox("Multiple Lines", options=SCHEMA.get("MultipleLines", ["No", "Yes"]))
            with r3_c3:
                man_internet = st.selectbox("Internet Service", options=SCHEMA.get("InternetService", ["Fiber optic", "DSL", "No"]))
            with r3_c4:
                man_contract = st.selectbox("Contract", options=SCHEMA.get("Contract", ["Monthly", "One year", "Two year"]))

            r4_c1, r4_c2, r4_c3, r4_c4 = st.columns(4)
            with r4_c1:
                man_online_sec = st.selectbox("Online Security", options=SCHEMA.get("OnlineSecurity", ["No", "Yes"]))
            with r4_c2:
                man_online_bkp = st.selectbox("Online Backup", options=SCHEMA.get("OnlineBackup", ["No", "Yes"]))
            with r4_c3:
                man_dev_prot = st.selectbox("Device Protection", options=SCHEMA.get("DeviceProtection", ["No", "Yes"]))
            with r4_c4:
                man_tech_supp = st.selectbox("Tech Support", options=SCHEMA.get("TechSupport", ["No", "Yes"]))

            r5_c1, r5_c2 = st.columns(2)
            with r5_c1:
                man_stream_tv = st.selectbox("Streaming TV", options=SCHEMA.get("StreamingTV", ["Yes", "No"]))
            with r5_c2:
                man_stream_mov = st.selectbox("Streaming Movies", options=SCHEMA.get("StreamingMovies", ["Yes", "No"]))

            st.subheader("Billing & Payment")
            r6_c1, r6_c2, r6_c3, r6_c4 = st.columns(4)
            with r6_c1:
                man_paperless = st.selectbox("Paperless Billing", options=SCHEMA.get("PaperlessBilling", ["Yes", "No"]))
            with r6_c2:
                man_payment = st.selectbox("Payment Method", options=SCHEMA.get("PaymentMethod", ["Manual", "Bank transfer (automatic)", "Credit card (automatic)"]))
            with r6_c3:
                man_monthly = st.number_input("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=85.0, step=0.5)
            with r6_c4:
                man_total = st.number_input("Total Charges ($)", min_value=0.0, max_value=9000.0, value=170.0, step=1.0)

            man_submitted = st.form_submit_button("Predict Manual Prospect", type="primary")

        if man_submitted:
            payload = {
                "customerID": man_customer_id,
                "gender": man_gender,
                "SeniorCitizen": int(man_senior),
                "Partner": man_partner,
                "Dependents": man_dependents,
                "tenure": float(man_tenure),
                "PhoneService": man_phone,
                "MultipleLines": man_lines,
                "InternetService": man_internet,
                "OnlineSecurity": man_online_sec,
                "OnlineBackup": man_online_bkp,
                "DeviceProtection": man_dev_prot,
                "TechSupport": man_tech_supp,
                "StreamingTV": man_stream_tv,
                "StreamingMovies": man_stream_mov,
                "Contract": man_contract,
                "PaperlessBilling": man_paperless,
                "PaymentMethod": man_payment,
                "MonthlyCharges": float(man_monthly),
                "TotalCharges": float(man_total),
            }
            with st.spinner("Scoring prospect via FastAPI service..."):
                try:
                    resp = requests.post(f"{API_BASE_URL}/explain", json=payload, timeout=5.0)
                    if resp.status_code == 200:
                        man_pred = resp.json()
                        st.success(f"Prospect Scored: Churn Probability = {man_pred['churn_probability']:.1%}, Status = {man_pred['prediction_label']} ({man_pred['risk_segment']} Risk)")
                    else:
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                except Exception as exc:
                    st.error(f"Could not connect to FastAPI at {API_BASE_URL}: {exc}")


# ---------------------------------------------------------------------------
# PAGE 3: EXPLAINABLE AI (SHAP & LIME)
# ---------------------------------------------------------------------------
elif page == "3. Explainable AI":
    st.title("🔍 Explainable AI: SHAP & LIME Interpretability")
    st.markdown(
        "Cooperative game theory (SHAP) and local surrogate modeling (LIME) breakdown of churn risk factors."
    )

    exp_tabs = st.tabs(["Customer Explanation (Live API)", "Global Feature Drivers", "SHAP vs LIME Agreement"])

    # Tab 1: Live Explanation via API
    with exp_tabs[0]:
        st.subheader("Targeted Customer Explanation & Retention Actions")
        sample_high_risk = {
            "customerID": "HIGH-RISK-DEMO",
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 2.0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "Yes",
            "Contract": "Monthly",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Manual",
            "MonthlyCharges": 89.85,
            "TotalCharges": 179.70,
        }

        if st.button("Generate Explanation for High-Risk Profile", type="primary"):
            with st.spinner("Generating SHAP attributions via FastAPI /explain..."):
                try:
                    resp = requests.post(f"{API_BASE_URL}/explain", json=sample_high_risk, timeout=10.0)
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"Customer #{data['customer_id']} Scored: {data['churn_probability']:.1%} Churn Risk ({data['risk_segment']})")

                        # SHAP waterfall bar chart
                        shap_feats = data.get("top_shap_features", [])
                        if shap_feats:
                            f_df = pd.DataFrame(shap_feats)
                            f_df["color"] = f_df["shap_value"].apply(lambda v: "#c62828" if v > 0 else "#2e7d32")
                            fig = px.bar(
                                f_df,
                                x="shap_value",
                                y="feature",
                                orientation="h",
                                title="Local SHAP Feature Contributions (+ Churn / - Retain)",
                                color="color",
                                color_discrete_map="identity",
                            )
                            fig.update_layout(yaxis={"categoryorder": "total ascending"})
                            st.plotly_chart(fig, use_container_width=True)

                        # Recommendations
                        st.subheader("Prescribed Retention Actions")
                        recs = data.get("recommendations", [])
                        for r in recs:
                            badge_color = "badge-high" if r["priority"] == "High" else "badge-medium"
                            st.markdown(
                                f"""
                                <div class='metric-card'>
                                    <span class='{badge_color}'>{r['priority']} Priority</span>
                                    <h4>{r['risk_factor']}</h4>
                                    <p><strong>Evidence:</strong> {r['evidence_value']}</p>
                                    <p><strong>Action:</strong> {r['action']}</p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                    else:
                        st.error(f"API Error ({resp.status_code}): {resp.text}")
                except Exception as e:
                    st.error(f"Failed to query FastAPI /explain: {e}")

    # Tab 2: Global Visualizations
    with exp_tabs[1]:
        st.subheader("Global Attributions Across Customer Population")
        g1, g2 = st.columns(2)
        with g1:
            beeswarm_img = FIGURES_DIR / "13_shap_global_beeswarm.png"
            if beeswarm_img.exists():
                st.image(str(beeswarm_img), caption="Global SHAP Beeswarm Distribution", use_container_width=True)
        with g2:
            bar_img = FIGURES_DIR / "14_shap_global_bar_importance.png"
            if bar_img.exists():
                st.image(str(bar_img), caption="Mean |SHAP Value| Feature Importance", use_container_width=True)

        st.subheader("Key Feature Interactions & Dependence")
        d1, d2 = st.columns(2)
        with d1:
            dep_tenure = FIGURES_DIR / "15_shap_dependence_tenure.png"
            if dep_tenure.exists():
                st.image(str(dep_tenure), caption="Tenure vs Churn Impact", use_container_width=True)
        with d2:
            dep_mc = FIGURES_DIR / "16_shap_dependence_monthlycharges.png"
            if dep_mc.exists():
                st.image(str(dep_mc), caption="Monthly Charges vs Churn Impact", use_container_width=True)

    # Tab 3: SHAP vs LIME Agreement
    with exp_tabs[2]:
        st.subheader("SHAP vs LIME Explainability Consensus")
        exp_meta = META.get("explainability", {})
        agreement = exp_meta.get("shap_lime_agreement", {})

        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            st.metric("Test Cohort Sample", f"{agreement.get('sample_cohort_size', 50)} Customers")
        with ac2:
            st.metric("Top-5 Feature Overlap", f"{agreement.get('mean_top_k_feature_overlap', 0.672):.1%}")
        with ac3:
            st.metric("Spearman Rank Correlation", f"{agreement.get('mean_spearman_rank_correlation', 0.2960):.4f}")

        st.markdown("---")
        agree_img = FIGURES_DIR / "21_shap_lime_agreement.png"
        if agree_img.exists():
            st.image(str(agree_img), caption="Consensus Metrics between Tree SHAP and LIME Surrogates", use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE 4: PREDICTION HISTORY
# ---------------------------------------------------------------------------
elif page == "4. Prediction History":
    st.title("📜 Prediction History & Audit Log")
    st.markdown(
        "Historical predictions persisted in PostgreSQL and retrieved via FastAPI `/predictions/history`."
    )

    filter_col1, filter_col2 = st.columns([1, 3])
    with filter_col1:
        segment_filter = st.selectbox("Filter Risk Segment", options=["All", "High", "Medium", "Low"])
        limit = st.slider("Records to Fetch", min_value=10, max_value=200, value=50, step=10)

    query_param = f"?limit={limit}"
    if segment_filter != "All":
        query_param += f"&risk_segment={segment_filter}"

    with st.spinner("Fetching prediction logs from API..."):
        try:
            resp = requests.get(f"{API_BASE_URL}/predictions/history{query_param}", timeout=4.0)
            if resp.status_code == 200:
                history_data = resp.json()
                if history_data:
                    st.write(f"Displaying **{len(history_data)}** recent predictions from database:")

                    table_rows = []
                    for h in history_data:
                        first_rec = h["recommendations"][0]["action"] if h.get("recommendations") else "N/A"
                        table_rows.append(
                            {
                                "Prediction ID": h.get("prediction_id"),
                                "Customer ID": h.get("customer_id"),
                                "Data Split": h.get("data_split", "N/A"),
                                "Churn Probability": f"{h.get('churn_probability', 0):.1%}",
                                "Prediction": "Churn" if h.get("churn_prediction") == 1 else "Retained",
                                "Risk Segment": h.get("risk_segment"),
                                "Model Version": h.get("model_version"),
                                "Primary Recommendation": first_rec,
                                "Logged At": h.get("created_at"),
                            }
                        )

                    hist_df = pd.DataFrame(table_rows)
                    st.dataframe(hist_df, use_container_width=True)
                else:
                    st.info("No prediction history found. Run batch scoring script `python scripts/score_all_customers.py` or submit live predictions.")
            else:
                st.error(f"API Error ({resp.status_code}): {resp.text}")
        except Exception as e:
            st.warning(f"Could not reach FastAPI `/predictions/history` at {API_BASE_URL}: {e}")
            st.info("Ensure the FastAPI server is running: `uvicorn api.main:app --port 8000`")
