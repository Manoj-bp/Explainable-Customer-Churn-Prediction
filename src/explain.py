"""Explainability engine using SHAP and LIME with business retention recommendation generator.

Produces:
- Global SHAP: Beeswarm summary, Bar importance, Dependence plots.
- Local SHAP: Waterfall plots for individual customer risk profiles.
- Local LIME: Tabular explanation comparison on representative customers.
- Business Translation: Plain-language churn drivers and targeted retention suggestions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lime
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, MODELS_DIR, TARGET_COLUMN, logger


def load_model_and_test_data() -> Tuple[Any, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load best model, test partition, and background train partition."""
    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    train_df = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")

    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].astype(int)
    X_train = train_df.drop(columns=[TARGET_COLUMN])

    return best_model, X_test, y_test, X_train


def get_tree_shap_explanation(
    model: Any, X_sample: pd.DataFrame
) -> shap.Explanation:
    """Generate SHAP Explanation object for positive class (Churn = 1)."""
    explainer = shap.TreeExplainer(model)
    shap_explanation = explainer(X_sample)

    # In modern SHAP, for binary classification with trees, values have shape (N, features, 2)
    # or (N, features). If 3D, slice index 1 (positive churn class)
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


def generate_global_shap_plots(
    explanation: shap.Explanation,
    save_dir: Path = FIGURES_DIR,
):
    """Generate and save global beeswarm, bar, and dependence plots."""
    logger.info("Generating Global SHAP visualizations...")

    # 1. Beeswarm summary plot
    fig = plt.figure(figsize=(10, 7))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title("SHAP Global Summary: Feature Impact on Churn Probability", fontsize=13, pad=12)
    plt.tight_layout()
    summary_path = save_dir / "13_shap_global_beeswarm.png"
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 13_shap_global_beeswarm.png")

    # 2. Bar plot (mean absolute SHAP)
    fig = plt.figure(figsize=(10, 6))
    shap.plots.bar(explanation, max_display=15, show=False)
    plt.title("Top 15 Most Important Features by Mean |SHAP Value|", fontsize=13, pad=12)
    plt.tight_layout()
    bar_path = save_dir / "14_shap_global_bar_importance.png"
    plt.savefig(bar_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 14_shap_global_bar_importance.png")

    # 3. Dependence plot for tenure
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.scatter(
        explanation[:, "tenure"],
        color=explanation[:, "MonthlyCharges"],
        ax=ax,
        show=False,
    )
    ax.set_title("SHAP Dependence: Tenure vs Churn Impact (Color: MonthlyCharges)")
    plt.tight_layout()
    dep_tenure_path = save_dir / "15_shap_dependence_tenure.png"
    plt.savefig(dep_tenure_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 15_shap_dependence_tenure.png")

    # 4. Dependence plot for MonthlyCharges
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.scatter(
        explanation[:, "MonthlyCharges"],
        color=explanation[:, "tenure"],
        ax=ax,
        show=False,
    )
    ax.set_title("SHAP Dependence: MonthlyCharges vs Churn Impact (Color: Tenure)")
    plt.tight_layout()
    dep_charges_path = save_dir / "16_shap_dependence_monthlycharges.png"
    plt.savefig(dep_charges_path, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 16_shap_dependence_monthlycharges.png")

    # 5. Dependence plot for charges_per_tenure
    if "charges_per_tenure" in explanation.feature_names:
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.plots.scatter(
            explanation[:, "charges_per_tenure"],
            color=explanation[:, "total_services_count"],
            ax=ax,
            show=False,
        )
        ax.set_title("SHAP Dependence: Charges Per Tenure (Color: Services Count)")
        plt.tight_layout()
        dep_cpt_path = save_dir / "17_shap_dependence_contract.png"
        plt.savefig(dep_cpt_path, dpi=200, bbox_inches="tight")
        plt.close()
        logger.info("Saved: 17_shap_dependence_contract.png")


def generate_local_waterfall_plots(
    model: Any,
    explanation: shap.Explanation,
    X_sample: pd.DataFrame,
    y_sample: pd.Series,
    save_dir: Path = FIGURES_DIR,
) -> Tuple[int, int]:
    """Generate SHAP waterfall plots for a high-risk churner and a low-risk retained customer."""
    logger.info("Generating Local SHAP Waterfall plots...")
    probabilities = model.predict_proba(X_sample)[:, 1]

    # Find highest risk customer and lowest risk customer
    high_risk_idx = int(np.argmax(probabilities))
    low_risk_idx = int(np.argmin(probabilities))

    # High-Risk Waterfall
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation[high_risk_idx], max_display=10, show=False)
    plt.title(
        f"Local SHAP Explanation: High Risk Customer (Churn Prob: {probabilities[high_risk_idx]:.1%})",
        fontsize=12,
        pad=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "18_shap_local_waterfall_high_risk.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 18_shap_local_waterfall_high_risk.png")

    # Low-Risk Waterfall
    fig = plt.figure(figsize=(10, 6))
    shap.plots.waterfall(explanation[low_risk_idx], max_display=10, show=False)
    plt.title(
        f"Local SHAP Explanation: Low Risk Customer (Churn Prob: {probabilities[low_risk_idx]:.1%})",
        fontsize=12,
        pad=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "19_shap_local_waterfall_low_risk.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 19_shap_local_waterfall_low_risk.png")

    return high_risk_idx, low_risk_idx


def generate_lime_comparison(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    sample_idx: int,
    save_dir: Path = FIGURES_DIR,
) -> Dict[str, float]:
    """Generate LIME explanation for the same high-risk sample and save comparison plot."""
    logger.info(f"Generating LIME explanation for sample index {sample_idx}...")

    explainer_lime = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=["Retain", "Churn"],
        mode="classification",
        random_state=42,
    )

    sample_instance = X_test.iloc[sample_idx].values
    exp = explainer_lime.explain_instance(
        data_row=sample_instance,
        predict_fn=model.predict_proba,
        num_features=10,
    )

    # Save LIME plot
    fig = exp.as_pyplot_figure()
    plt.title(
        f"LIME Local Explanation (High-Risk Customer Sample #{sample_idx})",
        fontsize=12,
        pad=10,
    )
    plt.tight_layout()
    plt.savefig(save_dir / "20_lime_explanation_high_risk.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info("Saved: 20_lime_explanation_high_risk.png")

    lime_weights = dict(exp.as_list())
    return lime_weights


def translate_drivers_to_business_advice(
    top_features: List[Tuple[str, float]],
    raw_customer_row: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """Translate numerical SHAP feature attributions into actionable executive advice.

    Args:
        top_features: List of (feature_name, shap_value) sorted by magnitude.
        raw_customer_row: Optional original customer row before encoding.

    Returns:
        Structured dictionary with risk level, top drivers, and recommended retention tactics.
    """
    driver_explanations = []
    actions = []

    for feat, val in top_features:
        if val > 0:  # Feature increases churn risk
            if "Contract" in feat or "Month-to-month" in feat:
                driver_explanations.append(
                    "Customer is on a flexible month-to-month plan with no long-term commitment."
                )
                actions.append(
                    "Offer 12-month contract renewal discount (e.g. 15% bill credit for 6 months)."
                )
            elif "tenure" in feat:
                driver_explanations.append(
                    "Short tenure indicates high vulnerability during initial customer lifecycle."
                )
                actions.append(
                    "Enroll in white-glove onboarding and schedule a proactive customer success call."
                )
            elif "Fiber optic" in feat:
                driver_explanations.append(
                    "Fiber optic subscribers experience higher sensitivity to service reliability and cost."
                )
                actions.append(
                    "Provide free 3-month TechSupport trial and router hardware inspection."
                )
            elif "Electronic check" in feat:
                driver_explanations.append(
                    "Manual electronic check payment correlates with higher payment friction and churn."
                )
                actions.append(
                    "Incentivize automatic billing setup with a one-time $10 account credit."
                )
            elif "MonthlyCharges" in feat or "charges_per_tenure" in feat:
                driver_explanations.append(
                    "High monthly billing rate creates price sensitivity."
                )
                actions.append(
                    "Offer bundle optimization or right-sizing plan to eliminate unused features."
                )
            elif "OnlineSecurity" in feat or "TechSupport" in feat:
                driver_explanations.append(
                    "Lack of security and support services reduces perceived stickiness and value."
                )
                actions.append(
                    "Bundle complimentary Online Security & Device Protection for 6 months."
                )

    # Deduplicate actions
    dedup_actions = list(dict.fromkeys(actions))
    dedup_explanations = list(dict.fromkeys(driver_explanations))

    return {
        "top_churn_drivers": dedup_explanations[:4],
        "recommended_retention_actions": dedup_actions[:4],
    }


def run_explainability_pipeline() -> Dict[str, Any]:
    """Execute complete explainability workflow: Global SHAP, Local SHAP, LIME, and Business Insights."""
    logger.info("Executing Explainability Pipeline...")
    model, X_test, y_test, X_train = load_model_and_test_data()

    # Use a sample of test data (e.g., 300 instances) for fast, robust SHAP calculation
    sample_size = min(300, len(X_test))
    X_sample = X_test.iloc[:sample_size].copy()
    y_sample = y_test.iloc[:sample_size].copy()

    explanation = get_tree_shap_explanation(model, X_sample)

    # 1. Global SHAP Visualizations
    generate_global_shap_plots(explanation)

    # 2. Local SHAP Visualizations
    high_idx, low_idx = generate_local_waterfall_plots(
        model, explanation, X_sample, y_sample
    )

    # 3. LIME Comparison on the high risk sample
    lime_top_features = generate_lime_comparison(
        model, X_train, X_sample, high_idx
    )

    # 4. Extract Top Global Drivers
    mean_abs_shap = np.abs(explanation.values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:10]
    top_global_drivers = [
        {"feature": explanation.feature_names[i], "mean_abs_shap": float(mean_abs_shap[i])}
        for i in top_indices
    ]

    # 5. Extract High Risk Sample Drivers and Business Retention Advice
    sample_shap_values = explanation.values[high_idx]
    sample_top_pairs = sorted(
        zip(explanation.feature_names, sample_shap_values),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:8]

    high_risk_prob = float(model.predict_proba(X_sample.iloc[[high_idx]])[0, 1])
    business_advice = translate_drivers_to_business_advice(sample_top_pairs)

    explain_summary = {
        "top_global_drivers": top_global_drivers,
        "high_risk_sample_index": high_idx,
        "high_risk_probability": high_risk_prob,
        "high_risk_retention_advice": business_advice,
        "lime_top_features": lime_top_features,
    }

    with open(MODELS_DIR / "explainability_summary.json", "w") as f:
        json.dump(explain_summary, f, indent=2)

    logger.info("Explainability Pipeline completed successfully.")
    return explain_summary


if __name__ == "__main__":
    summary = run_explainability_pipeline()
    print("\n=== Explainability Pipeline Summary ===")
    print("Top 5 Global Drivers:")
    for d in summary["top_global_drivers"][:5]:
        print(f"  - {d['feature']}: {d['mean_abs_shap']:.4f}")
    print(f"\nHigh-Risk Sample (Idx: {summary['high_risk_sample_index']}, Prob: {summary['high_risk_probability']:.1%}):")
    print("Top Churn Drivers:")
    for drv in summary["high_risk_retention_advice"]["top_churn_drivers"]:
        print(f"  * {drv}")
    print("Recommended Retention Actions:")
    for act in summary["high_risk_retention_advice"]["recommended_retention_actions"]:
        print(f"  -> {act}")

