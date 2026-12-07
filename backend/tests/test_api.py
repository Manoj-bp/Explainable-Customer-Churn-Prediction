"""Unit tests for FastAPI REST API endpoints and Pydantic schema validation.

Tests verify:
- GET /health handler returns HealthResponse with model and threshold metadata
- POST /predict handler returns standardized ChurnPredictionResponse
- POST /explain handler returns SHAP attributions and targeted recommendations
- POST /predict/batch scores multiple customer instances
- GET /predictions/history retrieves prediction history from database
- GET /model/metrics retrieves benchmark and evaluation metrics
- Category-bug fix: unknown values raise ValidationError (which FastAPI translates to HTTP 422)
- Negative tenure raises ValidationError (HTTP 422)
- Pipeline transformation and SHAP output shape
"""

import asyncio
import os
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

# Set SQLite override for test execution
os.environ["TEST_USE_SQLITE"] = "1"

from api import main as api_main
from api.main import (
    CustomerInput,
    ChurnPredictionResponse,
    HealthResponse,
    explain,
    get_customer,
    get_historical_predictions,
    get_metrics,
    health_check,
    predict,
    predict_batch,
    predict_by_customer_id,
)
from src.predict import get_predictor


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
        "PaymentMethod": "Manual",  # 'Manual' is the correct value (not 'Electronic check')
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


def test_predict_handler_standardized_response(valid_customer_dict):
    """Test predict() endpoint returns standardized ChurnPredictionResponse."""
    customer = CustomerInput(**valid_customer_dict)
    res = predict(customer)

    assert isinstance(res, ChurnPredictionResponse)
    assert res.customer_id == "API-TEST-99"
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.churn_prediction in [0, 1]
    assert res.prediction_label in ["Churn", "Retained"]
    assert res.risk_segment in ["High", "Medium", "Low"]
    assert 0.0 < res.decision_threshold < 1.0
    assert res.model_version == "RandomForest-v2.0"


def test_explain_handler_standardized_response(valid_customer_dict):
    """Test explain() returns top SHAP contributions and business recommendations."""
    customer = CustomerInput(**valid_customer_dict)
    res = explain(customer)

    assert isinstance(res, ChurnPredictionResponse)
    assert res.customer_id == "API-TEST-99"
    assert res.top_shap_features is not None
    assert len(res.top_shap_features) > 0
    assert res.recommendations is not None
    assert len(res.recommendations) > 0

    for rec in res.recommendations:
        assert "risk_factor" in rec
        assert "evidence_value" in rec
        assert "action" in rec
        assert "priority" in rec


def test_predict_batch_handler(valid_customer_dict):
    """Test predict_batch() scores multiple customer records."""
    customers = [CustomerInput(**valid_customer_dict), CustomerInput(**valid_customer_dict)]
    scored = predict_batch(customers)

    assert len(scored) == 2
    assert "churn_probability" in scored[0]
    assert "prediction_label" in scored[0]


def test_predictions_history_handler():
    """Test get_historical_predictions() retrieves predictions from database."""
    history = get_historical_predictions(limit=10)
    assert isinstance(history, list)


def test_model_metrics_handler():
    """Test get_metrics() retrieves model evaluation metrics."""
    metrics = get_metrics()
    assert "evaluation" in metrics or "training" in metrics


def test_shap_output_shape(valid_customer_dict):
    """Test pipeline transform shape and SHAP explanation output shape."""
    import pandas as pd
    predictor = get_predictor()
    df = pd.DataFrame([valid_customer_dict])
    X_proc = predictor.preprocessor.transform(df)

    assert X_proc.shape[0] == 1
    assert X_proc.shape[1] == len(predictor.preprocessor.feature_names_)

    shap_values = predictor.explainer(X_proc)
    if len(shap_values.values.shape) == 3:
        assert shap_values.values.shape[1] == X_proc.shape[1]
    else:
        assert shap_values.values.shape[1] == X_proc.shape[1]


def test_api_lifespan_initializes_database(monkeypatch):
    initialized = []
    monkeypatch.setattr(api_main, "init_database", lambda: initialized.append(True))

    async def run_lifespan():
        async with api_main.lifespan(api_main.app):
            assert initialized == [True]

    asyncio.run(run_lifespan())


# ---------------------------------------------------------------------------
# Category-Bug Tests: ValidationError (FastAPI HTTP 422) on Unknown Categories
# ---------------------------------------------------------------------------
def test_unknown_payment_method_raises_422(valid_customer_dict):
    """'Electronic check' does not exist in training data -> raises ValidationError (HTTP 422)."""
    bad = valid_customer_dict.copy()
    bad["PaymentMethod"] = "Electronic check"
    with pytest.raises(ValidationError) as exc_info:
        CustomerInput(**bad)
    assert "Electronic check" in str(exc_info.value)


def test_unknown_payment_method_mailed_check(valid_customer_dict):
    """'Mailed check' does not exist in training data -> raises ValidationError (HTTP 422)."""
    bad = valid_customer_dict.copy()
    bad["PaymentMethod"] = "Mailed check"
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


def test_unknown_contract_month_to_month(valid_customer_dict):
    """'Month-to-month' does not exist in training data -> raises ValidationError (HTTP 422)."""
    bad = valid_customer_dict.copy()
    bad["Contract"] = "Month-to-month"
    with pytest.raises(ValidationError) as exc_info:
        CustomerInput(**bad)
    assert "Month-to-month" in str(exc_info.value)


def test_unknown_multiple_lines_no_phone_service(valid_customer_dict):
    """'No phone service' does not exist in training data -> raises ValidationError (HTTP 422)."""
    bad = valid_customer_dict.copy()
    bad["MultipleLines"] = "No phone service"
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


def test_unknown_online_security_no_internet_service(valid_customer_dict):
    """'No internet service' does not exist in training data -> raises ValidationError (HTTP 422)."""
    bad = valid_customer_dict.copy()
    bad["OnlineSecurity"] = "No internet service"
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


def test_pydantic_validation_negative_tenure(valid_customer_dict):
    """Negative tenure must raise ValidationError (HTTP 422)."""
    bad = valid_customer_dict.copy()
    bad["tenure"] = -10.0
    with pytest.raises(ValidationError):
        CustomerInput(**bad)


# ---------------------------------------------------------------------------
# Tests for Customer ID Lookup and ID-Based Prediction Endpoints
# ---------------------------------------------------------------------------
def test_get_customer_valid_id():
    """Existing customer ID retrieves customer profile dict with 200."""
    cust = get_customer("0002-ORFBO")
    assert cust is not None
    assert cust["customer_id"] == "0002-ORFBO"
    assert cust["contract"] in ["Monthly", "One year", "Two year"]
    assert cust["tenure"] >= 0


def test_get_customer_invalid_id_raises_404():
    """Unknown customer ID raises HTTP 404 with standard guidance message."""
    with pytest.raises(HTTPException) as exc_info:
        get_customer("NON-EXISTENT-CUST-9999")
    assert exc_info.value.status_code == 404
    assert "Customer ID not found" in exc_info.value.detail


def test_get_customer_empty_id_raises_422():
    """Empty customer ID raises HTTP 422."""
    with pytest.raises(HTTPException) as exc_info:
        get_customer("   ")
    assert exc_info.value.status_code == 422


def test_predict_by_customer_id_valid():
    """Predict by valid Customer ID returns structured ChurnPredictionResponse with SHAP and LIME."""
    res = predict_by_customer_id("0002-ORFBO", include_lime=True)
    assert isinstance(res, ChurnPredictionResponse)
    assert res.customer_id == "0002-ORFBO"
    assert 0.0 <= res.churn_probability <= 1.0
    assert res.churn_prediction in [0, 1]
    assert res.prediction_label in ["Churn", "Retained"]
    assert res.risk_segment in ["High", "Medium", "Low"]
    assert len(res.top_shap_features) > 0
    assert len(res.lime_explanation) > 0
    assert res.customer_profile is not None
    assert res.customer_profile["customer_id"] == "0002-ORFBO"


def test_predict_by_customer_id_invalid_raises_404():
    """Predicting non-existent customer ID raises HTTP 404."""
    with pytest.raises(HTTPException) as exc_info:
        predict_by_customer_id("CUST-DOES-NOT-EXIST-404")
    assert exc_info.value.status_code == 404
    assert "Customer ID not found" in exc_info.value.detail


def test_predict_by_customer_id_empty_raises_422():
    """Empty customer ID raises HTTP 422."""
    with pytest.raises(HTTPException) as exc_info:
        predict_by_customer_id("")
    assert exc_info.value.status_code == 422

