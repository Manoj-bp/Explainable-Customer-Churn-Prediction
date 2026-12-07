"""Explainability engine using SHAP and LIME with business retention recommendation generator.

Features:
- Explainer Factory: TreeExplainer for Tree models (RF, XGBoost, CatBoost), LinearExplainer for Logistic Regression.
- Global SHAP: Beeswarm summary, Bar importance, Dependence plots.
- Local SHAP: Waterfall plots with human-readable feature names.
- Local LIME: Tabular per-customer explanation.
- SHAP-vs-LIME Agreement Metric: Top-5 feature overlap and Spearman rank correlation over a customer cohort.
- Business Retention Recommendation Engine:
    - Driven by BOTH SHAP attributions and raw customer record.
    - Fixed defects:
        * 'Manual' payment method recognized (not 'Electronic check').
        * Exact feature matching (avoids matching _Yes columns).
        * TechSupport / OnlineSecurity offers ONLY made if customer does NOT already have the service.
    - Returns: risk_factor, evidence_value, action, priority.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, MODELS_DIR, TARGET_COLUMN, logger

# Human-readable feature name dictionary
FEATURE_NAME_MAP: Dict[str, str] = {
    "tenure": "Tenure (Months)",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
    "charges_per_tenure": "Charges per Tenure Ratio",
    "total_services_count": "Total Subscribed Services",
    "is_automatic_payment": "Automatic Payment Enrolled",
    "has_streaming_bundle": "Streaming Bundle (TV & Movies)",
    "tenure_bin_0-12m": "Tenure: 0-12 Months",
    "tenure_bin_13-24m": "Tenure: 13-24 Months",
    "tenure_bin_25-48m": "Tenure: 25-48 Months",
    "tenure_bin_49-60m": "Tenure: 49-60 Months",
    "tenure_bin_>60m": "Tenure: >60 Months",
    "gender_Male": "Gender: Male",
    "gender_Female": "Gender: Female",
    "SeniorCitizen_1": "Senior Citizen",
    "Partner_Yes": "Partner: Yes",
    "Dependents_Yes": "Dependents: Yes",
    "PhoneService_Yes": "Phone Service: Yes",
    "MultipleLines_Yes": "Multiple Lines: Yes",
    "InternetService_Fiber optic": "Internet: Fiber Optic",
    "InternetService_No": "Internet: None",
    "InternetService_DSL": "Internet: DSL",
    "OnlineSecurity_Yes": "Online Security: Yes",
    "OnlineBackup_Yes": "Online Backup: Yes",
    "DeviceProtection_Yes": "Device Protection: Yes",
    "TechSupport_Yes": "Tech Support: Yes",
    "StreamingTV_Yes": "Streaming TV: Yes",
    "StreamingMovies_Yes": "Streaming Movies: Yes",
    "Contract_One year": "Contract: One Year",
    "Contract_Two year": "Contract: Two Year",
    "Contract_Monthly": "Contract: Monthly",
    "PaperlessBilling_Yes": "Paperless Billing: Yes",
    "PaymentMethod_Credit card (automatic)": "Payment: Credit Card (Automatic)",
    "PaymentMethod_Manual": "Payment: Manual",
    "PaymentMethod_Bank transfer (automatic)": "Payment: Bank Transfer (Automatic)",
}


def humanize_feature_name(feat: str) -> str:
    """Map raw encoded feature name to clean human-readable representation."""
    return FEATURE_NAME_MAP.get(feat, feat.replace("_", ": "))


def load_model_and_test_data() -> Tuple[Any, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    """Load best model, test partition, background train partition, and raw test split."""
    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    train_df = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    raw_test_df = pd.read_parquet(DATA_PROCESSED_DIR / "raw_test.parquet")

    drop_cols = [TARGET_COLUMN, "data_split"]
    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])
    y_test = test_df[TARGET_COLUMN].astype(int)
    X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])

    return best_model, X_test, y_test, X_train, raw_test_df


# ---------------------------------------------------------------------------
# Explainer Factory (Works for all 4 models)
# ---------------------------------------------------------------------------
def build_explainer(
    model: Any,
    X_background: pd.DataFrame | None = None,
) -> Any:
    """Explainer factory: TreeExplainer for Tree models, LinearExplainer for Logistic Regression.

    Guarantees compatibility whichever candidate model is selected.
    """
    model_name = type(model).__name__.lower()
    logger.info(f"Building SHAP explainer for model type: {type(model).__name__}")

    if "logistic" in model_name:
        if X_background is not None:
            masker = shap.maskers.Independent(X_background, max_samples=100)
            return shap.LinearExplainer(model, masker=masker)
        return shap.LinearExplainer(model)
    elif "randomforest" in model_name or "xgb" in model_name or "catboost" in model_name:
        return shap.TreeExplainer(model)
    else:
        # Generic fallback
        if X_background is not None:
            return shap.Explainer(model.predict_proba, X_background)
        return shap.Explainer(model)


def get_shap_explanation(
    explainer: Any,
    X_sample: pd.DataFrame,
) -> shap.Explanation:
    """Compute positive churn class (index 1) SHAP Explanation."""
    shap_explanation = explainer(X_sample)

    # For binary classifiers returning 3D array (samples, features, classes), slice class 1
    if len(shap_explanation.values.shape) == 3:
        explanation_churn = shap.Explanation(
            values=shap_explanation.values[:, :, 1],
            base_values=shap_explanation.base_values[:, 1],
            data=shap_explanation.data,
            feature_names=shap_explanation.feature_names,
        )
    else:
        explanation_churn = shap_explanation

    return explanation_churn


# ---------------------------------------------------------------------------
# Global SHAP Visualizations
# ---------------------------------------------------------------------------
def generate_global_shap_plots(
    explanation: shap.Explanation,
    save_dir: Path = FIGURES_DIR,
):
    """Generate and save global beeswarm, bar, and dependence plots."""
    logger.info("Generating Global SHAP visualizations...")

    # Beeswarm summary plot
    fig = plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP Global Summary: Feature Impact on Churn Probability", fontsize=13, pad=12)
    plt.tight_layout()
    summary_path = save_dir / "13_shap_global_beeswarm.png"
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 13_shap_global_beeswarm.png")

    # Bar plot (mean absolute SHAP)
    fig = plt.figure(figsize=(10, 6))
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Top 15 Most Important Features by Mean |SHAP Value|", fontsize=13, pad=12)
    plt.tight_layout()
    bar_path = save_dir / "14_shap_global_bar_importance.png"
    plt.savefig(bar_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 14_shap_global_bar_importance.png")

    # Dependence plot for tenure
    if "tenure" in explanation.feature_names:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.scatter(
            explanation[:, "tenure"],
            color=explanation[:, "MonthlyCharges"] if "MonthlyCharges" in explanation.feature_names else None,
            ax=ax,
            show=False,
        )
        ax.set_title("SHAP Dependence: Tenure vs Churn Impact (Color: MonthlyCharges)")
        plt.tight_layout()
        plt.savefig(save_dir / "15_shap_dependence_tenure.png", dpi=200, bbox_inches="tight")
        plt.close()
        logger.info("Saved: 15_shap_dependence_tenure.png")

    # Dependence plot for MonthlyCharges
    if "MonthlyCharges" in explanation.feature_names:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.scatter(
            explanation[:, "MonthlyCharges"],
            color=explanation[:, "tenure"] if "tenure" in explanation.feature_names else None,
            ax=ax,
            show=False,
        )
        ax.set_title("SHAP Dependence: MonthlyCharges vs Churn Impact (Color: Tenure)")
        plt.tight_layout()
        plt.savefig(save_dir / "16_shap_dependence_monthlycharges.png", dpi=200, bbox_inches="tight")
        plt.close()
        logger.info("Saved: 16_shap_dependence_monthlycharges.png")

    # Dependence plot for charges_per_tenure
    if "charges_per_tenure" in explanation.feature_names:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.scatter(
            explanation[:, "charges_per_tenure"],
            color=explanation[:, "total_services_count"] if "total_services_count" in explanation.feature_names else None,
            ax=ax,
            show=False,
        )
        ax.set_title("SHAP Dependence: Charges Per Tenure (Color: Services Count)")
        plt.tight_layout()
        plt.savefig(save_dir / "17_shap_dependence_contract.png", dpi=200, bbox_inches="tight")
        plt.close()
        logger.info("Saved: 17_shap_dependence_contract.png")


def generate_local_waterfall_plots(
    model: Any,
    explanation: shap.Explanation,
    X_sample: pd.DataFrame,
    save_dir: Path = FIGURES_DIR,
) -> Tuple[int, int]:
    """Generate SHAP waterfall plots for a high-risk churner and a low-risk customer."""
    logger.info("Generating Local SHAP Waterfall plots...")
    probabilities = model.predict_proba(X_sample)[:, 1]

    high_risk_idx = int(np.argmax(probabilities))
    low_risk_idx = int(np.argmin(probabilities))

    # High-Risk Waterfall with humanized feature names
    exp_high = explanation[high_risk_idx]
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp_high, max_display=10, show=False)
    plt.title(
        f"Local SHAP Waterfall: High-Risk Customer (Predicted Churn: {probabilities[high_risk_idx]:.1%})",
        fontsize=12,
        pad=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "18_shap_local_waterfall_high_risk.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 18_shap_local_waterfall_high_risk.png")

    # Low-Risk Waterfall
    exp_low = explanation[low_risk_idx]
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(exp_low, max_display=10, show=False)
    plt.title(
        f"Local SHAP Waterfall: Low-Risk Customer (Predicted Churn: {probabilities[low_risk_idx]:.1%})",
        fontsize=12,
        pad=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "19_shap_local_waterfall_low_risk.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 19_shap_local_waterfall_low_risk.png")

    return high_risk_idx, low_risk_idx


# ---------------------------------------------------------------------------
# LIME Per-Customer Explanations & SHAP-vs-LIME Agreement
# ---------------------------------------------------------------------------
def build_lime_explainer(
    X_train_proc: pd.DataFrame,
    random_state: int = 42,
) -> lime.lime_tabular.LimeTabularExplainer:
    """Build LIME Tabular Explainer initialized on training partition."""
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_proc.values,
        feature_names=X_train_proc.columns.tolist(),
        class_names=["Retain", "Churn"],
        mode="classification",
        random_state=random_state,
    )


def explain_single_customer_lime(
    model: Any,
    lime_explainer: lime.lime_tabular.LimeTabularExplainer,
    customer_vector: np.ndarray,
    num_features: int = 8,
) -> Dict[str, float]:
    """Generate LIME feature weights for a single customer instance."""
    exp = lime_explainer.explain_instance(
        data_row=customer_vector,
        predict_fn=model.predict_proba,
        num_features=num_features,
    )
    return dict(exp.as_list())


def compute_shap_lime_agreement(
    model: Any,
    explainer_shap: Any,
    explainer_lime: lime.lime_tabular.LimeTabularExplainer,
    X_sample: pd.DataFrame,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute SHAP-vs-LIME agreement metric (Top-5 feature overlap & Spearman rank correlation).

    Evaluated across a sample cohort of customers.
    """
    logger.info(f"Computing SHAP-vs-LIME agreement on cohort sample of {len(X_sample)} customers...")
    shap_exp = get_shap_explanation(explainer_shap, X_sample)
    feature_names = X_sample.columns.tolist()

    overlaps = []
    spearman_corrs = []

    for idx in range(len(X_sample)):
        row = X_sample.iloc[idx].values
        # 1. SHAP top features
        shap_vals = shap_exp.values[idx]
        sorted_shap_indices = np.argsort(np.abs(shap_vals))[::-1][:top_k]
        top_shap_features = [feature_names[i] for i in sorted_shap_indices]

        # 2. LIME top features
        lime_weights = explain_single_customer_lime(model, explainer_lime, row, num_features=top_k)
        # LIME weights keys are rule expressions (e.g. 'tenure <= 12.0'); extract feature name
        top_lime_features = []
        for rule_str in lime_weights.keys():
            matched_feat = None
            for f in feature_names:
                if f in rule_str:
                    matched_feat = f
                    break
            if matched_feat:
                top_lime_features.append(matched_feat)
            else:
                top_lime_features.append(rule_str)

        # Overlap fraction
        overlap_count = len(set(top_shap_features) & set(top_lime_features))
        overlaps.append(overlap_count / top_k)

        # Spearman rank correlation across union of top features
        union_features = list(dict.fromkeys(top_shap_features + top_lime_features))
        shap_ranks = [top_shap_features.index(f) if f in top_shap_features else top_k + 1 for f in union_features]
        lime_ranks = [top_lime_features.index(f) if f in top_lime_features else top_k + 1 for f in union_features]

        if len(union_features) > 1 and len(set(shap_ranks)) > 1 and len(set(lime_ranks)) > 1:
            rho, _ = spearmanr(shap_ranks, lime_ranks)
            if not np.isnan(rho):
                spearman_corrs.append(float(rho))
            else:
                spearman_corrs.append(0.0)
        else:
            spearman_corrs.append(0.0)

    mean_overlap = float(np.mean(overlaps))
    mean_spearman = float(np.mean(spearman_corrs))

    agreement_results = {
        "sample_cohort_size": len(X_sample),
        "top_k_evaluated": top_k,
        "mean_top_k_feature_overlap": round(mean_overlap, 4),
        "mean_spearman_rank_correlation": round(mean_spearman, 4),
    }

    logger.info(
        f"SHAP-vs-LIME Agreement: Mean Top-{top_k} Overlap: {mean_overlap:.1%}, "
        f"Mean Spearman Rank Correlation: {mean_spearman:.4f}"
    )

    # Plot agreement summary
    fig, ax = plt.subplots(figsize=(7, 4.5))
    metrics_to_plot = ["Top-5 Feature Overlap", "Spearman Rank Correlation"]
    values = [mean_overlap, mean_spearman]
    bars = ax.bar(metrics_to_plot, values, color=["#2b5c8f", "#e66101"], width=0.45)
    ax.set_ylim(-0.1, 1.0)
    ax.set_ylabel("Agreement Metric Score", fontsize=11)
    ax.set_title("Explainability Consensus: SHAP vs LIME Agreement Across Customer Cohort", fontsize=12)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    agreement_fig_path = FIGURES_DIR / "21_shap_lime_agreement.png"
    plt.savefig(agreement_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved: 21_shap_lime_agreement.png")

    return agreement_results


# ---------------------------------------------------------------------------
# Rewritten Business Retention Recommendation Engine
# ---------------------------------------------------------------------------
def generate_retention_recommendations(
    raw_customer: Dict[str, Any] | pd.Series,
    shap_contributions: List[Tuple[str, float]],
) -> List[Dict[str, str]]:
    """Generate targeted business retention recommendations.

    Combines BOTH SHAP direction/magnitude AND actual raw customer account attributes.
    Fixes known legacy defects:
    - Recognizes 'Manual' payment method (the actual training category, not 'Electronic check').
    - Precise feature matching (does not match _Yes columns inappropriately).
    - Checks whether customer ALREADY HAS TechSupport or OnlineSecurity before recommending them.
    - Contract migration recommended only when customer is on 'Monthly' contract.

    Returns:
        List of dicts: [ {risk_factor, evidence_value, action, priority} ]
    """
    if isinstance(raw_customer, pd.Series):
        customer = raw_customer.to_dict()
    else:
        customer = dict(raw_customer)

    # Convert shap contributions to a lookup dict
    shap_map = {feat: val for feat, val in shap_contributions}

    recommendations: List[Dict[str, str]] = []

    # 1. CONTRACT RECOMMENDATION
    contract_val = str(customer.get("Contract", "Monthly")).strip()
    contract_monthly_shap = shap_map.get("Contract_Monthly", 0.0)
    contract_two_year_shap = shap_map.get("Contract_Two year", 0.0)
    # If customer is on Monthly plan AND contract structure increases churn risk
    if contract_val == "Monthly" and (contract_monthly_shap > 0 or contract_two_year_shap < 0):
        priority = "High" if contract_monthly_shap > 0.05 else "Medium"
        recommendations.append(
            {
                "risk_factor": "Flexible monthly contract without long-term lock-in",
                "evidence_value": f"Contract = '{contract_val}' (SHAP impact: +{contract_monthly_shap:.3f})",
                "action": "Offer 1-year contract migration with a 15% discount for the first 6 months.",
                "priority": priority,
            }
        )

    # 2. PAYMENT METHOD RECOMMENDATION
    payment_method = str(customer.get("PaymentMethod", "")).strip()
    payment_manual_shap = shap_map.get("PaymentMethod_Manual", 0.0)
    auto_pay_shap = shap_map.get("is_automatic_payment", 0.0)
    # Trigger ONLY for Manual payments (actual category) and when it drives churn
    if payment_method == "Manual" and (payment_manual_shap > 0 or auto_pay_shap < 0):
        recommendations.append(
            {
                "risk_factor": "Manual payment method friction and lack of automatic billing",
                "evidence_value": f"PaymentMethod = '{payment_method}' (SHAP impact: +{payment_manual_shap:.3f})",
                "action": "Incentivize enrollment in automatic bank/credit card debit with a one-time $10 account credit.",
                "priority": "Medium",
            }
        )

    # 3. TECHSUPPORT RECOMMENDATION (Strict: ONLY if customer does NOT already have TechSupport)
    tech_support = str(customer.get("TechSupport", "No")).strip()
    internet_service = str(customer.get("InternetService", "No")).strip()
    fiber_shap = shap_map.get("InternetService_Fiber optic", 0.0)
    ts_shap = shap_map.get("TechSupport_Yes", 0.0)
    if tech_support != "Yes" and internet_service in ["Fiber optic", "DSL"]:
        # Only suggest if TechSupport is missing AND broadband is present
        priority = "High" if internet_service == "Fiber optic" else "Medium"
        recommendations.append(
            {
                "risk_factor": "Broadband internet connection without technical support service",
                "evidence_value": f"InternetService = '{internet_service}', TechSupport = '{tech_support}'",
                "action": "Provide complimentary 3-month TechSupport trial and router diagnostic.",
                "priority": priority,
            }
        )

    # 4. ONLINE SECURITY / DEVICE PROTECTION RECOMMENDATION (Strict: ONLY if customer lacks OnlineSecurity)
    online_sec = str(customer.get("OnlineSecurity", "No")).strip()
    dev_prot = str(customer.get("DeviceProtection", "No")).strip()
    if online_sec != "Yes" and internet_service in ["Fiber optic", "DSL"]:
        recommendations.append(
            {
                "risk_factor": "Unprotected internet connection lacking cybersecurity add-ons",
                "evidence_value": f"OnlineSecurity = '{online_sec}', DeviceProtection = '{dev_prot}'",
                "action": "Bundle complimentary Online Security & Device Protection for first 6 months.",
                "priority": "Medium",
            }
        )

    # 5. EARLY LIFECYCLE / TENURE ONBOARDING RECOMMENDATION
    tenure_val = float(customer.get("tenure", 0))
    tenure_shap = shap_map.get("tenure", 0.0)
    tenure_bin_shap = shap_map.get("tenure_bin_0-12m", 0.0)
    if tenure_val <= 12 and (tenure_shap > 0 or tenure_bin_shap > 0 or abs(tenure_shap) > 0.02):
        recommendations.append(
            {
                "risk_factor": "High onboarding lifecycle vulnerability in first 12 months",
                "evidence_value": f"Tenure = {int(tenure_val)} month(s)",
                "action": "Enroll in proactive onboarding workflow and schedule a 30-day customer success check-in call.",
                "priority": "High",
            }
        )

    # 6. HIGH MONTHLY CHARGES RATE PLAN OPTIMIZATION
    monthly_val = float(customer.get("MonthlyCharges", 0.0))
    monthly_shap = shap_map.get("MonthlyCharges", 0.0)
    cpt_shap = shap_map.get("charges_per_tenure", 0.0)
    if monthly_val >= 70.0 and (monthly_shap > 0 or cpt_shap > 0):
        recommendations.append(
            {
                "risk_factor": "Elevated monthly billing rate causing price sensitivity",
                "evidence_value": f"MonthlyCharges = ${monthly_val:.2f} (SHAP impact: +{monthly_shap:.3f})",
                "action": "Perform billing rightsizing review to eliminate unused features or optimize bundle tier.",
                "priority": "Medium",
            }
        )

    # Sort recommendations by priority (High first, then Medium, then Low)
    priority_order = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(key=lambda x: priority_order.get(x["priority"], 3))

    return recommendations


def translate_drivers_to_business_advice(
    top_features: List[Tuple[str, float]],
    raw_customer_row: Optional[pd.Series | Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compatibility adapter converting recommendation list into summary format."""
    if raw_customer_row is None:
        raw_customer_row = {}

    recs = generate_retention_recommendations(raw_customer_row, top_features)
    return {
        "top_churn_drivers": [f"{r['risk_factor']} ({r['evidence_value']})" for r in recs[:4]],
        "recommended_retention_actions": [r["action"] for r in recs[:4]],
        "structured_recommendations": recs,
    }


# ---------------------------------------------------------------------------
# Explainability Pipeline Execution
# ---------------------------------------------------------------------------
def run_explainability_pipeline() -> Dict[str, Any]:
    """Execute complete explainability workflow: Global SHAP, Local SHAP, LIME, and Consensus."""
    logger.info("Executing Complete Explainability Pipeline...")
    model, X_test, y_test, X_train, raw_test_df = load_model_and_test_data()

    # Explainer Factory (RF / XGBoost / CatBoost / Logistic Regression)
    explainer = build_explainer(model, X_background=X_train)

    # Use a sample of test data (300 rows) for fast, robust SHAP calculation
    sample_size = min(300, len(X_test))
    X_sample = X_test.iloc[:sample_size].copy()

    explanation = get_shap_explanation(explainer, X_sample)

    # 1. Global Visualizations
    generate_global_shap_plots(explanation)

    # 2. Local Waterfall Plots
    high_idx, low_idx = generate_local_waterfall_plots(model, explanation, X_sample)

    # 3. LIME Explainer & Agreement Analysis
    lime_explainer = build_lime_explainer(X_train)
    lime_sample_size = min(50, len(X_sample))
    agreement_metrics = compute_shap_lime_agreement(
        model, explainer, lime_explainer, X_sample.iloc[:lime_sample_size], top_k=5
    )

    # 4. Extract Top Global Drivers
    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:10]
    top_global_drivers = [
        {
            "feature": explanation.feature_names[i],
            "human_label": humanize_feature_name(explanation.feature_names[i]),
            "mean_abs_shap": float(mean_abs_shap[i]),
        }
        for i in top_indices
    ]

    # 5. Extract Sample Recommendations
    sample_shap_pairs = list(zip(explanation.feature_names, explanation.values[high_idx]))
    sample_raw_row = raw_test_df.iloc[high_idx].to_dict()
    sample_recommendations = generate_retention_recommendations(sample_raw_row, sample_shap_pairs)

    explain_summary = {
        "model_type": type(model).__name__,
        "top_global_drivers": top_global_drivers,
        "high_risk_sample_index": high_idx,
        "high_risk_probability": round(float(model.predict_proba(X_sample.iloc[[high_idx]])[0, 1]), 4),
        "shap_lime_agreement": agreement_metrics,
        "sample_recommendations": sample_recommendations,
    }

    with open(MODELS_DIR / "explainability_summary.json", "w", encoding="utf-8") as f:
        json.dump(explain_summary, f, indent=2)

    logger.info("Explainability Pipeline completed successfully.")
    return explain_summary


if __name__ == "__main__":
    summary = run_explainability_pipeline()
    print("\n=== Explainability Pipeline Complete ===")
    print(f"Model In Service: {summary['model_type']}")
    print("\nTop 5 Global Drivers:")
    for d in summary["top_global_drivers"][:5]:
        print(f"  - {d['human_label']}: {d['mean_abs_shap']:.4f}")
    print("\nSHAP vs LIME Agreement:")
    print(f"  - Top-5 Feature Overlap: {summary['shap_lime_agreement']['mean_top_k_feature_overlap']:.1%}")
    print(f"  - Spearman Rank Correlation: {summary['shap_lime_agreement']['mean_spearman_rank_correlation']:.4f}")
    print(f"\nSample Recommendations for High-Risk Customer #{summary['high_risk_sample_index']}:")
    for r in summary["sample_recommendations"]:
        print(f"  [{r['priority']}] {r['risk_factor']} -> {r['action']}")
