"""Unit tests for Phase 2 evaluation, threshold tuning, and ranking metrics."""

import numpy as np
import pytest

from src.evaluate import (
    compute_lift_and_precision_at_k,
    compute_metrics_at_threshold,
    find_optimal_thresholds_on_validation,
)


@pytest.fixture
def sample_eval_predictions():
    """Synthetic probabilities and ground truth labels for testing metrics."""
    np.random.seed(42)
    n = 200
    y_true = np.random.binomial(1, 0.3, size=n)
    # Give churners higher average probabilities
    y_proba = np.clip(y_true * 0.4 + np.random.uniform(0.1, 0.5, size=n), 0.0, 1.0)
    return y_true, y_proba


def test_lift_and_precision_at_k(sample_eval_predictions):
    """Verify top-decile lift and precision@k computations."""
    y_true, y_proba = sample_eval_predictions
    res = compute_lift_and_precision_at_k(y_true, y_proba, ks=[10, 50, 100])

    assert "lift_top_decile" in res
    assert res["lift_top_decile"] > 1.0  # signal must produce lift > 1.0
    assert 0.0 <= res["precision_at_10"] <= 1.0
    assert 0.0 <= res["precision_at_50"] <= 1.0
    assert 0.0 <= res["precision_at_100"] <= 1.0


def test_threshold_selection_on_validation_returns_three_distinct_thresholds(sample_eval_predictions):
    """Verify find_optimal_thresholds_on_validation returns F1-opt, recall-priority, cost-based."""
    y_true, y_proba = sample_eval_predictions
    f1_th, rec_th, cost_th, sweep_df = find_optimal_thresholds_on_validation(
        y_true, y_proba, offer_cost=50.0, customer_value=500.0
    )

    assert 0.05 <= f1_th <= 0.95
    assert 0.05 <= rec_th <= 0.95
    assert 0.05 <= cost_th <= 0.95
    assert len(sweep_df) == 91
    assert "net_savings_usd" in sweep_df.columns
    # Cost-based threshold should generally be lower than F1-optimal when customer value >> offer cost
    assert cost_th <= f1_th + 0.10


def test_compute_metrics_at_threshold_net_savings(sample_eval_predictions):
    """Verify confusion matrix and net savings calculation."""
    y_true, y_proba = sample_eval_predictions
    metrics = compute_metrics_at_threshold(y_true, y_proba, threshold=0.50, offer_cost=50.0, customer_value=500.0)

    cm = metrics["confusion_matrix"]
    assert cm["TP"] + cm["FP"] + cm["FN"] + cm["TN"] == len(y_true)
    assert "net_retention_savings_usd" in metrics
    expected_savings = cm["TP"] * (500.0 - 50.0) - cm["FP"] * 50.0
    assert metrics["net_retention_savings_usd"] == pytest.approx(expected_savings, rel=1e-3)

