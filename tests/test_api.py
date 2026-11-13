"""Unit tests for FastAPI REST API endpoints and schema validation.

Phase 0 changes:
- Updated valid_customer_dict to use categories that exist in training data
  ('Manual' instead of 'Electronic check').
- Added test_unknown_payment_method_returns_422 to verify the category-bug fix:
  unknown values must return HTTP 422, never a silent prediction.
- Added test_unknown_contract_returns_422 for the same reason.
"""

import pytest
from pydantic import ValidationError

from api.main import (
    CustomerInput,
    ExplanationResponse,
    HealthResponse,
    PredictionResponse,
    explain,
    health_check,
    predict,
    predict_batch,
)


@pytest.fixture
def valid_customer_dict():
    """Customer dict using category values that exist in training data."""
    return {
        "customerID": "API-TEST-99",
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
        "PaymentMethod": "Manual",   # 'Manual' is the correct value (not 'Electronic check')
        "MonthlyCharges": 89.85,
        "TotalCharges": 179.70,
    }


def test_health_check_handler():
    """Test health_check() returns valid HealthResponse."""
    res = health_check()
    assert isinstance(res, HealthResponse)
    assert res.status == "healthy"
    assert res.model_name in [
        "RandomForestClassifier", "CatBoostClassifier", "XGBClassifier", "LogisticRegression"
    ]
    assert res.feature_count > 15
    assert 0.0 < res.optimal_threshold < 1.0


def test_predict_handler(valid_customer_dict):
    """Test predict() endpoint returns valid prediction and probability."""
    customer = CustomerInput(**valid_customer_dict)
    res = predict(customer)

    assert isinstance(res, PredictionResponse)
    assert res.customer_id == "API-TEST-99"
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.prediction_label in ["Churn", "Retained"]
    assert res.risk_tier in ["High", "Medium", "Low"]


def test_explain_handler(valid_customer_dict):
    """Test explain() returns top SHAP contributions and business recommendations."""
    customer = CustomerInput(**valid_customer_dict)
    res = explain(customer)

    assert isinstance(res, ExplanationResponse)
    assert len(res.top_shap_contributions) > 0
    assert len(res.retention_recommendations) > 0
    assert len(res.business_drivers) > 0


def test_predict_batch_handler(valid_customer_dict):
    """Test predict_batch() scores multiple customer records."""
    customers = [CustomerInput(**valid_customer_dict), CustomerInput(**valid_customer_dict)]
    scored = predict_batch(customers)

    assert len(scored) == 2
    assert "churn_probability" in scored[0]
    assert "prediction_label" in scored[0]


def test_pydantic_validation_negative_tenure(valid_customer_dict):
    """Test Pydantic schema validation rejects negative tenure values."""
    invalid = valid_customer_dict.copy()
    invalid["tenure"] = -5.0
    with pytest.raises(ValidationError):
        CustomerInput(**invalid)


# ---------------------------------------------------------------------------
# Phase 0 category-bug fix: unknown values must raise ValidationError (→ HTTP 422)
# ---------------------------------------------------------------------------

def test_unknown_payment_method_raises_validation_error(valid_customer_dict):
    """'Electronic check' does not exist in training data → must raise ValidationError.

    Before the fix: CustomerInput accepted it and handle_unknown='ignore' silently
    zeroed the OHE columns, producing a meaningless prediction.
    After the fix: Pydantic raises ValidationError before inference ever runs.
    """
    bad = valid_customer_dict.copy()
    bad["PaymentMethod"] = "Electronic check"
    with pytest.raises(ValidationError) as exc_info:
        CustomerInput(**bad)
    # The error message should mention the disallowed value
    assert "Electronic check" in str(exc_info.value) or "PaymentMethod" in str(exc_info.value)


def test_unknown_payment_method_mailed_check(valid_customer_dict):
    """'Mailed check' does not exist in training data → must raise ValidationError."""
    bad = valid_customer_dict.copy()
    bad["PaymentMethod"] = "Mailed check"
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


def test_unknown_contract_month_to_month(valid_customer_dict):
    """'Month-to-month' does not exist in training data → must raise ValidationError.
    The correct value is 'Monthly'.
    """
    bad = valid_customer_dict.copy()
    bad["Contract"] = "Month-to-month"
    with pytest.raises(ValidationError) as exc_info:
        CustomerInput(**bad)
    assert "Month-to-month" in str(exc_info.value) or "Contract" in str(exc_info.value)


def test_unknown_multiple_lines_no_phone_service(valid_customer_dict):
    """'No phone service' does not exist in training data → must raise ValidationError."""
    bad = valid_customer_dict.copy()
    bad["MultipleLines"] = "No phone service"
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


def test_unknown_online_security_no_internet_service(valid_customer_dict):
    """'No internet service' does not exist in training data → must raise ValidationError."""
    bad = valid_customer_dict.copy()
    bad["OnlineSecurity"] = "No internet service"
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


def test_valid_payment_methods_accepted(valid_customer_dict):
    """All three valid PaymentMethod values must be accepted without error."""
    valid_methods = ["Manual", "Bank transfer (automatic)", "Credit card (automatic)"]
    for method in valid_methods:
        d = valid_customer_dict.copy()
        d["PaymentMethod"] = method
        customer = CustomerInput(**d)
        assert customer.PaymentMethod == method


def test_valid_contracts_accepted(valid_customer_dict):
    """All three valid Contract values must be accepted without error."""
    valid_contracts = ["Monthly", "One year", "Two year"]
    for contract in valid_contracts:
        d = valid_customer_dict.copy()
        d["Contract"] = contract
        customer = CustomerInput(**d)
        assert customer.Contract == contract
