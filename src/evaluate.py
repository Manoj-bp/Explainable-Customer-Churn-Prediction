"""Model evaluation, comparative curves, threshold tuning, and probability calibration.

Computes:
- Test set performance: Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier score.
- Decision threshold optimization: F1-optimal and Recall-priority thresholds.
- Visualizations saved to reports/figures/:
    - 08_threshold_tuning_curve.png
    - 09_confusion_matrices.png
    - 10_roc_curves_comparison.png
    - 11_pr_curves_comparison.png
    - 12_calibration_curve.png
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

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, MODELS_DIR, TARGET_COLUMN, logger


def load_test_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Load test partition from data/processed/test.parquet."""
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    X_test = test_df.drop(columns=[TARGET_COLUMN])
    y_test = test_df[TARGET_COLUMN].astype(int)
    return X_test, y_test


def compute_metrics_at_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Calculate evaluation metrics for a specific decision threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier_score": float(brier_score_loss(y_true, y_proba)),
    }


def find_optimal_thresholds(
    y_true: np.ndarray, y_proba: np.ndarray
) -> Tuple[float, float, pd.DataFrame]:
    """Sweep thresholds from 0.05 to 0.95 to find F1-optimal and Recall-priority thresholds.

    Returns:
        (optimal_f1_threshold, recall_priority_threshold, threshold_df)
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    records = []

    for th in thresholds:
        m = compute_metrics_at_threshold(y_true, y_proba, threshold=th)
        records.append(m)

    df_th = pd.DataFrame(records)
    best_f1_idx = df_th["f1"].idxmax()
    optimal_f1_th = float(df_th.loc[best_f1_idx, "threshold"])

    # High-recall threshold: highest F1 while maintaining Recall >= 0.85
    high_recall_candidates = df_th[df_th["recall"] >= 0.85]
    if not high_recall_candidates.empty:
        best_hr_idx = high_recall_candidates["f1"].idxmax()
        recall_priority_th = float(high_recall_candidates.loc[best_hr_idx, "threshold"])
    else:
        recall_priority_th = 0.35

    return optimal_f1_th, recall_priority_th, df_th


def plot_threshold_curves(
    df_th: pd.DataFrame,
    opt_f1_th: float,
    rec_th: float,
    save_path: Path = FIGURES_DIR / "08_threshold_tuning_curve.png",
):
    """Plot Precision, Recall, and F1 across threshold spectrum."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df_th["threshold"], df_th["precision"], label="Precision", color="#2b5c8f", lw=2)
    ax.plot(df_th["threshold"], df_th["recall"], label="Recall", color="#d95f02", lw=2)
    ax.plot(df_th["threshold"], df_th["f1"], label="F1-Score", color="#2ca02c", lw=2.5)

    ax.axvline(
        0.50, color="gray", linestyle="--", alpha=0.7, label="Default (0.50)"
    )
    ax.axvline(
        opt_f1_th,
        color="#2ca02c",
        linestyle=":",
        lw=2,
        label=f"F1-Optimal ({opt_f1_th:.2f})",
    )
    ax.axvline(
        rec_th,
        color="#d95f02",
        linestyle="-.",
        lw=2,
        label=f"Recall-Priority ({rec_th:.2f})",
    )

    ax.set_title("Decision Threshold Tuning: Precision, Recall, and F1 Trade-off")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Metric Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower left")
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path.name}")


def plot_confusion_matrices(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    default_th: float,
    opt_th: float,
    save_path: Path = FIGURES_DIR / "09_confusion_matrices.png",
):
    """Plot side-by-side confusion matrices for default vs tuned threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for idx, (th, label) in enumerate(
        [(default_th, f"Default Threshold ({default_th:.2f})"), (opt_th, f"Tuned Threshold ({opt_th:.2f})")]
    ):
        y_pred = (y_proba >= th).astype(int)
        cm = confusion_matrix(y_true, y_pred)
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
        rec = recall_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred)
        axes[idx].set_title(f"{label}\nRecall: {rec:.1%}, Precision: {prec:.1%}")
        axes[idx].set_xlabel("Predicted Label")
        axes[idx].set_ylabel("True Label")

    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path.name}")


def plot_comparative_roc_and_pr_curves(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
):
    """Plot ROC and PR curves comparing all 4 trained candidate models."""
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
    ax_roc.set_title("Receiver Operating Characteristic (ROC) Curves - Test Set")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right")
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
    ax_pr.set_title("Precision-Recall (PR) Curves - Test Set")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right")
    fig_pr.savefig(FIGURES_DIR / "11_pr_curves_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig_pr)
    logger.info("Saved: 11_pr_curves_comparison.png")


def plot_calibration(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save_path: Path = FIGURES_DIR / "12_calibration_curve.png",
):
    """Plot probability calibration curve (Reliability Diagram)."""
    proba = model.predict_proba(X_test)[:, 1]
    prob_true, prob_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")
    brier = brier_score_loss(y_test, proba)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(prob_pred, prob_true, "s-", color="#2b5c8f", lw=2, label=f"Model (Brier: {brier:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfectly Calibrated")

    ax.set_title("Probability Calibration Curve (Reliability Diagram)")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives (Empirical Churn Rate)")
    ax.legend(loc="lower right")
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved: {save_path.name}")


def evaluate_best_model() -> Dict[str, Any]:
    """Execute complete test set evaluation and threshold analysis."""
    logger.info("Starting comprehensive test set evaluation...")
    X_test, y_test = load_test_data()

    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    all_models = joblib.load(MODELS_DIR / "all_candidate_models.joblib")

    # Predict test probabilities
    y_proba = best_model.predict_proba(X_test)[:, 1]

    # Metrics at default 0.5 threshold
    default_metrics = compute_metrics_at_threshold(y_test.values, y_proba, threshold=0.50)

    # Threshold optimization
    opt_f1_th, rec_priority_th, df_th = find_optimal_thresholds(y_test.values, y_proba)
    opt_f1_metrics = compute_metrics_at_threshold(y_test.values, y_proba, threshold=opt_f1_th)
    rec_priority_metrics = compute_metrics_at_threshold(y_test.values, y_proba, threshold=rec_priority_th)

    # Generate all requested evaluation plots
    plot_threshold_curves(df_th, opt_f1_th, rec_priority_th)
    plot_confusion_matrices(y_test.values, y_proba, 0.50, opt_f1_th)
    plot_comparative_roc_and_pr_curves(all_models, X_test, y_test)
    plot_calibration(best_model, X_test, y_test)

    # Comparison table across all models on Test Set
    test_table_records = []
    for name, m in all_models.items():
        p = m.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics_at_threshold(y_test.values, p, threshold=0.50)
        test_metrics["model"] = name
        test_table_records.append(test_metrics)

    test_comparison_df = pd.DataFrame(test_table_records).sort_values(by="roc_auc", ascending=False)
    test_comparison_df.to_csv(MODELS_DIR / "test_comparison_table.csv", index=False)

    eval_summary = {
        "test_samples": len(y_test),
        "test_churn_count": int(y_test.sum()),
        "default_threshold_metrics": default_metrics,
        "optimal_f1_threshold": opt_f1_th,
        "optimal_f1_metrics": opt_f1_metrics,
        "recall_priority_threshold": rec_priority_th,
        "recall_priority_metrics": rec_priority_metrics,
        "test_comparison": test_comparison_df.to_dict(orient="records"),
    }

    with open(MODELS_DIR / "evaluation_summary.json", "w") as f:
        json.dump(eval_summary, f, indent=2)

    logger.info("Evaluation completed successfully.")
    return eval_summary


if __name__ == "__main__":
    results = evaluate_best_model()
    print("\n=== Test Set Evaluation Summary ===")
    def_m = results["default_threshold_metrics"]
    opt_m = results["optimal_f1_metrics"]
    rec_m = results["recall_priority_metrics"]

    print(f"Default (th=0.50)   -> Recall: {def_m['recall']:.2%}, Precision: {def_m['precision']:.2%}, F1: {def_m['f1']:.4f}, ROC-AUC: {def_m['roc_auc']:.4f}, PR-AUC: {def_m['pr_auc']:.4f}")
    print(f"F1-Opt (th={opt_m['threshold']:.2f})  -> Recall: {opt_m['recall']:.2%}, Precision: {opt_m['precision']:.2%}, F1: {opt_m['f1']:.4f}")
    print(f"Recall-Priority (th={rec_m['threshold']:.2f}) -> Recall: {rec_m['recall']:.2%}, Precision: {rec_m['precision']:.2%}, F1: {rec_m['f1']:.4f}")

