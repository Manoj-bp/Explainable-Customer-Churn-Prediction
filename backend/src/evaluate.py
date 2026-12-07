"""Model evaluation, comparative curves, threshold tuning, and probability calibration.

Strict Protocol:
- Threshold selection performed on VALIDATION DATA ONLY (zero test set leakage).
- Three explicit thresholds:
    1. F1-Optimal: Maximizes F1 score on validation set.
    2. Recall-Priority: Maximizes F1 subject to Recall >= 0.85 on validation set.
    3. Cost-Based: Maximizes Net Retention Savings given explicitly stated cost assumptions:
       - Retention offer cost: $50 (intervention expense)
       - Customer value / LTV: $500 (annual customer value retained)
- Comprehensive Metrics:
    - Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score, Confusion Matrix
    - NEW Lift (Top Decile)
    - NEW Precision@K (K = 100, 200, 500)
- Single held-out test set evaluation at the end of Phase 2 using the pre-selected thresholds.
- Generates publication diagnostic plots in reports/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    CUSTOMER_LTV,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    RETENTION_OFFER_COST,
    TARGET_COLUMN,
    logger,
)


def load_val_and_test_data() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Load validation and test partitions from data/processed/."""
    val_df = pd.read_parquet(DATA_PROCESSED_DIR / "val.parquet")
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")

    drop_cols = [TARGET_COLUMN, "data_split"]
    X_val = val_df.drop(columns=[c for c in drop_cols if c in val_df.columns])
    y_val = val_df[TARGET_COLUMN].astype(int)

    X_test = test_df.drop(columns=[c for c in drop_cols if c in test_df.columns])
    y_test = test_df[TARGET_COLUMN].astype(int)

    return X_val, y_val, X_test, y_test


def compute_lift_and_precision_at_k(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    ks: List[int] = [100, 200, 500],
) -> Dict[str, Any]:
    """Calculate Top-Decile Lift and Precision@K."""
    n = len(y_true)
    base_rate = float(np.mean(y_true))
    sorted_indices = np.argsort(y_proba)[::-1]

    # Top decile (top 10%)
    decile_size = max(1, int(n * 0.10))
    top_decile_idx = sorted_indices[:decile_size]
    top_decile_churn_rate = float(np.mean(y_true[top_decile_idx]))
    lift_top_decile = float(top_decile_churn_rate / base_rate) if base_rate > 0 else 1.0

    results: Dict[str, Any] = {
        "lift_top_decile": round(lift_top_decile, 4),
        "top_decile_churn_rate": round(top_decile_churn_rate, 4),
        "base_churn_rate": round(base_rate, 4),
    }

    for k in ks:
        if k <= n:
            top_k_idx = sorted_indices[:k]
            prec_k = float(np.mean(y_true[top_k_idx]))
            results[f"precision_at_{k}"] = round(prec_k, 4)
        else:
            results[f"precision_at_{k}"] = None

    return results


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.50,
    offer_cost: float = RETENTION_OFFER_COST,
    customer_value: float = CUSTOMER_LTV,
) -> Dict[str, Any]:
    """Calculate evaluation metrics, ranking metrics, and cost savings for a decision threshold."""
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Cost-benefit analysis:
    # True Positive: Saved customer generates (customer_value - offer_cost)
    # False Positive: Unnecessary outreach costs offer_cost
    # False Negative: Lost customer costs customer_value
    net_savings = float(tp * (customer_value - offer_cost) - fp * offer_cost)

    ranking_metrics = compute_lift_and_precision_at_k(y_true, y_proba)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
        },
        "net_retention_savings_usd": round(net_savings, 2),
        "ranking_metrics": ranking_metrics,
    }


def find_optimal_thresholds_on_validation(
    y_val: np.ndarray,
    y_proba_val: np.ndarray,
    offer_cost: float = RETENTION_OFFER_COST,
    customer_value: float = CUSTOMER_LTV,
) -> Tuple[float, float, float, pd.DataFrame]:
    """Sweep thresholds exclusively on VALIDATION data to find optimal decision thresholds.

    Returns:
        (optimal_f1_th, recall_priority_th, cost_based_th, threshold_sweep_df)
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    records = []

    for th in thresholds:
        m = compute_metrics_at_threshold(
            y_val,
            y_proba_val,
            threshold=th,
            offer_cost=offer_cost,
            customer_value=customer_value,
        )
        records.append(
            {
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "accuracy": m["accuracy"],
                "net_savings_usd": m["net_retention_savings_usd"],
            }
        )

    df_th = pd.DataFrame(records)

    # 1. F1-Optimal threshold
    best_f1_idx = df_th["f1"].idxmax()
    optimal_f1_th = float(df_th.loc[best_f1_idx, "threshold"])

    # 2. Recall-Priority threshold (Recall >= 0.85 with highest F1)
    high_recall_candidates = df_th[df_th["recall"] >= 0.85]
    if not high_recall_candidates.empty:
        best_hr_idx = high_recall_candidates["f1"].idxmax()
        recall_priority_th = float(high_recall_candidates.loc[best_hr_idx, "threshold"])
    else:
        recall_priority_th = 0.35

    # 3. Cost-Based threshold (Maximizes Net Retention Savings)
    best_cost_idx = df_th["net_savings_usd"].idxmax()
    cost_based_th = float(df_th.loc[best_cost_idx, "threshold"])

    logger.info(
        f"Validation Threshold Optimization:\n"
        f"  - F1-Optimal:       {optimal_f1_th:.2f} (F1: {df_th.loc[best_f1_idx, 'f1']:.4f})\n"
        f"  - Recall-Priority:  {recall_priority_th:.2f} (Recall: {df_th.loc[df_th['threshold']==recall_priority_th, 'recall'].values[0]:.2%})\n"
        f"  - Cost-Based:       {cost_based_th:.2f} (Max Savings: ${df_th.loc[best_cost_idx, 'net_savings_usd']:,.2f})"
    )

    return optimal_f1_th, recall_priority_th, cost_based_th, df_th


def plot_threshold_curves(
    df_th: pd.DataFrame,
    opt_f1_th: float,
    rec_th: float,
    cost_th: float,
    save_path: Path = FIGURES_DIR / "08_threshold_tuning_curve.png",
):
    """Plot Precision, Recall, F1, and Net Savings across threshold spectrum."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Subplot 1: Classification Metrics
    ax1.plot(df_th["threshold"], df_th["precision"], label="Precision", color="#2b5c8f", lw=2)
    ax1.plot(df_th["threshold"], df_th["recall"], label="Recall", color="#d95f02", lw=2)
    ax1.plot(df_th["threshold"], df_th["f1"], label="F1-Score", color="#2ca02c", lw=2.5)

    ax1.axvline(0.50, color="gray", linestyle="--", alpha=0.7, label="Default (0.50)")
    ax1.axvline(opt_f1_th, color="#2ca02c", linestyle=":", lw=2, label=f"F1-Optimal ({opt_f1_th:.2f})")
    ax1.axvline(rec_th, color="#d95f02", linestyle="-.", lw=2, label=f"Recall-Priority ({rec_th:.2f})")
    ax1.axvline(cost_th, color="#7570b3", linestyle="-", lw=2, label=f"Cost-Based ({cost_th:.2f})")

    ax1.set_title("Decision Threshold Optimization (Computed on Validation Data)", fontsize=13)
    ax1.set_ylabel("Metric Score", fontsize=11)
    ax1.set_ylim(0.0, 1.0)
    ax1.legend(loc="lower left", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Subplot 2: Net Financial Savings
    ax2.plot(df_th["threshold"], df_th["net_savings_usd"], color="#7570b3", lw=2.5, label="Net Retention Savings ($)")
    ax2.axvline(cost_th, color="#7570b3", linestyle="-", lw=2)
    ax2.set_title(f"Financial Impact Curve (Assumptions: LTV=${CUSTOMER_LTV:.0f}, Offer Cost=${RETENTION_OFFER_COST:.0f})", fontsize=11)
    ax2.set_xlabel("Decision Threshold", fontsize=11)
    ax2.set_ylabel("Net Savings (USD)", fontsize=11)
    ax2.set_xlim(0.05, 0.95)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path.name}")


def plot_confusion_matrices(
    y_test: np.ndarray,
    y_proba_test: np.ndarray,
    thresholds_dict: Dict[str, float],
    save_path: Path = FIGURES_DIR / "09_confusion_matrices.png",
):
    """Plot side-by-side confusion matrices for default vs tuned thresholds on test set."""
    n_plots = len(thresholds_dict)
    fig, axes = plt.subplots(1, n_plots, figsize=(4.5 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    for idx, (label, th) in enumerate(thresholds_dict.items()):
        y_pred = (y_proba_test >= th).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axes[idx],
            xticklabels=["Retained (0)", "Churn (1)"],
            yticklabels=["Retained (0)", "Churn (1)"],
        )
        rec = recall_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        axes[idx].set_title(f"{label} (th={th:.2f})\nRecall: {rec:.1%}, Precision: {prec:.1%}")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Label")

    plt.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path.name}")


def plot_comparative_roc_and_pr_curves(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
):
    """Plot ROC and PR curves comparing all 4 trained candidate models on held-out Test Set."""
    colors = {
        "Random Forest": "#1f77b4",
        "CatBoost": "#ff7f0e",
        "XGBoost": "#2ca02c",
        "Logistic Regression": "#d62728",
    }

    # 1. ROC Curves
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))
    for name, model in models_dict.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc_score = roc_auc_score(y_test, proba)
        c = colors.get(name, "black")
        ax_roc.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC = {auc_score:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.7, label="Random Chance (0.50)")
    ax_roc.set_title("Receiver Operating Characteristic (ROC) Curves - Held-Out Test Set")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(True, alpha=0.3)
    fig_roc.savefig(FIGURES_DIR / "10_roc_curves_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig_roc)
    logger.info("Saved: 10_roc_curves_comparison.png")

    # 2. Precision-Recall Curves
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6))
    baseline_churn_rate = float(y_test.mean())

    for name, model in models_dict.items():
        proba = model.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        c = colors.get(name, "black")
        ax_pr.plot(rec, prec, color=c, lw=2, label=f"{name} (PR-AUC = {pr_auc:.3f})")

    ax_pr.axhline(
        baseline_churn_rate,
        color="k",
        linestyle="--",
        lw=1.5,
        alpha=0.7,
        label=f"No-Skill Baseline ({baseline_churn_rate:.3f})",
    )
    ax_pr.set_title("Precision-Recall (PR) Curves - Held-Out Test Set")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right")
    ax_pr.grid(True, alpha=0.3)
    fig_pr.savefig(FIGURES_DIR / "11_pr_curves_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig_pr)
    logger.info("Saved: 11_pr_curves_comparison.png")


def plot_calibration(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: Path = FIGURES_DIR / "12_calibration_curve.png",
):
    """Plot probability calibration curve (Reliability Diagram) on Test Set."""
    proba = model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_test, proba)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(prob_pred, prob_true, "s-", color="#2b5c8f", lw=2, label=f"Model (Brier: {brier:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfectly Calibrated")

    ax.set_title("Probability Calibration Curve (Reliability Diagram) - Test Set")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Empirical Churn Rate)")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path.name}")


def evaluate_models_and_thresholds() -> Dict[str, Any]:
    """Execute complete validation threshold tuning and one-time test set evaluation."""
    logger.info("Loading validation and test partitions...")
    X_val, y_val, X_test, y_test = load_val_and_test_data()

    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    all_models = joblib.load(MODELS_DIR / "all_candidate_models.joblib")

    # 1. THRESHOLD OPTIMIZATION STRICTLY ON VALIDATION DATA
    y_val_proba = best_model.predict_proba(X_val)[:, 1]
    opt_f1_th, rec_priority_th, cost_based_th, df_th_val = find_optimal_thresholds_on_validation(
        y_val.values,
        y_val_proba,
        offer_cost=RETENTION_OFFER_COST,
        customer_value=CUSTOMER_LTV,
    )

    thresholds_dict = {
        "Default": 0.50,
        "F1-Optimal": opt_f1_th,
        "Recall-Priority": rec_priority_th,
        "Cost-Based": cost_based_th,
    }

    # Save threshold choices to JSON
    thresholds_payload = {
        "optimal_f1_threshold": opt_f1_th,
        "recall_priority_threshold": rec_priority_th,
        "cost_based_threshold": cost_based_th,
        "default_threshold": 0.50,
        "cost_assumptions": {
            "retention_offer_cost_usd": RETENTION_OFFER_COST,
            "customer_lifetime_value_usd": CUSTOMER_LTV,
            "note": "Declared a priori business assumptions for cost-benefit thresholding.",
        },
    }
    with open(MODELS_DIR / "thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds_payload, f, indent=2)

    # 2. GENERATE THRESHOLD PLOT (Computed on validation data)
    plot_threshold_curves(df_th_val, opt_f1_th, rec_priority_th, cost_based_th)

    # 3. EVALUATE ON HELD-OUT TEST SET (Used once, with pre-chosen thresholds)
    logger.info("Evaluating chosen thresholds on held-out Test Set...")
    y_test_proba = best_model.predict_proba(X_test)[:, 1]

    test_metrics_by_threshold = {}
    for name, th in thresholds_dict.items():
        test_metrics_by_threshold[name] = compute_metrics_at_threshold(
            y_test.values,
            y_test_proba,
            threshold=th,
            offer_cost=RETENTION_OFFER_COST,
            customer_value=CUSTOMER_LTV,
        )

    # Confusion matrices on test set
    plot_confusion_matrices(y_test.values, y_test_proba, thresholds_dict)

    # Comparative curves across all 4 models on Test Set
    plot_comparative_roc_and_pr_curves(all_models, X_test, y_test)
    plot_calibration(best_model, X_test, y_test)

    # 4. TEST SET COMPARISON TABLE ACROSS ALL CANDIDATE MODELS
    test_table_records = []
    for name, m in all_models.items():
        p = m.predict_proba(X_test)[:, 1]
        m_eval = compute_metrics_at_threshold(y_test.values, p, threshold=0.50)
        m_eval["model"] = name
        # Flatten ranking metrics
        for k, v in m_eval.pop("ranking_metrics").items():
            m_eval[k] = v
        test_table_records.append(m_eval)

    test_comparison_df = pd.DataFrame(test_table_records).sort_values(by="roc_auc", ascending=False)
    test_comparison_df.to_csv(MODELS_DIR / "test_comparison_table.csv", index=False)

    eval_summary = {
        "test_samples": len(y_test),
        "test_churn_count": int(y_test.sum()),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "threshold_selection_data": "validation_set_only",
        "thresholds": thresholds_payload,
        "test_metrics_by_threshold": test_metrics_by_threshold,
        "test_candidate_comparison": test_comparison_df.to_dict(orient="records"),
    }

    with open(MODELS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    logger.info("Test set evaluation completed successfully.")
    return eval_summary


if __name__ == "__main__":
    results = evaluate_models_and_thresholds()
    print("\n=== Held-Out Test Set Performance (Final Reporting) ===")
    for th_name, m in results["test_metrics_by_threshold"].items():
        print(
            f"[{th_name} | th={m['threshold']:.2f}] -> "
            f"Recall: {m['recall']:.2%}, Precision: {m['precision']:.2%}, "
            f"F1: {m['f1']:.4f}, ROC-AUC: {m['roc_auc']:.4f}, "
            f"Lift (Top Decile): {m['ranking_metrics']['lift_top_decile']:.2f}x, "
            f"Precision@100: {m['ranking_metrics']['precision_at_100']:.2%}, "
            f"Net Savings: ${m['net_retention_savings_usd']:,.2f}"
        )
