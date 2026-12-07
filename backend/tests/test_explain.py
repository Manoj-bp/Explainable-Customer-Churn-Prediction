"""Unit tests for Phase 3: Explainability Engine and Business Recommendations."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.explain import (
    build_explainer,
    generate_retention_recommendations,
    humanize_feature_name,
)


def test_explainer_factory_tree_and_linear():
    """Verify Explainer factory builds appropriate explainers for Tree and Linear models."""
    X = pd.DataFrame(
        {
            "feat1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "feat2": [0.5, 1.5, 2.5, 3.5, 4.5],
        }
    )
    y = np.array([0, 0, 1, 1, 1])

    rf = RandomForestClassifier(n_estimators=5, random_state=42)
    rf.fit(X, y)
    tree_explainer = build_explainer(rf, X_background=X)
    assert tree_explainer is not None

    lr = LogisticRegression()
    lr.fit(X, y)
    linear_explainer = build_explainer(lr, X_background=X)
    assert linear_explainer is not None


def test_humanize_feature_names():
    """Verify raw encoded feature names are mapped to readable labels."""
    assert humanize_feature_name("tenure") == "Tenure (Months)"
    assert humanize_feature_name("Contract_Monthly") == "Contract: Monthly"
    assert humanize_feature_name("PaymentMethod_Manual") == "Payment: Manual"


def test_recommendations_high_risk_hand_built_customer():
    """Test hand-built high-risk customer triggers expected recommendations."""
    raw_customer = {
        "Contract": "Monthly",
        "PaymentMethod": "Manual",
        "TechSupport": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "DeviceProtection": "No",
        "tenure": 3,
        "MonthlyCharges": 89.5,
    }
    shap_contributions = [
        ("Contract_Monthly", 0.08),
        ("PaymentMethod_Manual", 0.04),
        ("InternetService_Fiber optic", 0.06),
        ("tenure", 0.05),
        ("tenure_bin_0-12m", 0.03),
        ("MonthlyCharges", 0.04),
    ]

    recs = generate_retention_recommendations(raw_customer, shap_contributions)
    assert len(recs) >= 4

    rec_risk_factors = [r["risk_factor"] for r in recs]
    rec_actions = [r["action"] for r in recs]

    # Every item must contain the 4 required keys
    for r in recs:
        assert "risk_factor" in r
        assert "evidence_value" in r
        assert "action" in r
        assert "priority" in r
        assert r["priority"] in ["High", "Medium", "Low"]

    # 1. Monthly contract discount
    assert any("contract" in rf.lower() for rf in rec_risk_factors)
    # 2. Manual payment method
    assert any("manual payment" in rf.lower() for rf in rec_risk_factors)
    assert any("automatic" in act.lower() for act in rec_actions)
    # 3. TechSupport for fiber optic lacking TechSupport
    assert any("technical support" in rf.lower() for rf in rec_risk_factors)
    assert any("techsupport" in act.lower() for act in rec_actions)
    # 4. Early lifecycle onboarding (tenure <= 12)
    assert any("lifecycle" in rf.lower() for rf in rec_risk_factors)
    # 5. Billing rightsizing for high monthly charges
    assert any("billing rate" in rf.lower() for rf in rec_risk_factors)


def test_recommendations_low_risk_hand_built_customer():
    """Verify customer who already has TechSupport and Two-Year contract does NOT receive redundant offers."""
    raw_customer = {
        "Contract": "Two year",
        "PaymentMethod": "Bank transfer (automatic)",
        "TechSupport": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "Yes",
        "DeviceProtection": "Yes",
        "tenure": 65,
        "MonthlyCharges": 95.0,
    }
    shap_contributions = [
        ("Contract_Two year", -0.06),
        ("Contract_Monthly", 0.0),
        ("PaymentMethod_Manual", 0.0),
        ("tenure", -0.08),
        ("TechSupport_Yes", -0.02),
    ]

    recs = generate_retention_recommendations(raw_customer, shap_contributions)
    rec_actions_text = " ".join([r["action"] for r in recs]).lower()

    # Must NOT offer 1-year contract migration to someone on Two-Year
    assert "1-year contract migration" not in rec_actions_text
    # Must NOT offer automatic billing incentive to someone already using Bank Transfer
    assert "incentivize enrollment in automatic" not in rec_actions_text
    # Must NOT offer TechSupport to someone who already has TechSupport=Yes
    assert "techsupport trial" not in rec_actions_text
    # Must NOT offer Online Security to someone who already has it
    assert "online security & device protection" not in rec_actions_text
    # Must NOT trigger tenure onboarding for tenure = 65
    assert "proactive onboarding" not in rec_actions_text


def test_recommendations_no_internet_customer():
    """Verify customer with no internet service does NOT receive internet-related offers."""
    raw_customer = {
        "Contract": "Two year",
        "PaymentMethod": "Credit card (automatic)",
        "TechSupport": "No",
        "InternetService": "No",
        "OnlineSecurity": "No",
        "DeviceProtection": "No",
        "tenure": 40,
        "MonthlyCharges": 20.0,
    }
    shap_contributions = [
        ("InternetService_No", -0.05),
    ]

    recs = generate_retention_recommendations(raw_customer, shap_contributions)
    rec_actions_text = " ".join([r["action"] for r in recs]).lower()

    # No TechSupport offer if customer has no internet
    assert "techsupport" not in rec_actions_text
    assert "online security" not in rec_actions_text

