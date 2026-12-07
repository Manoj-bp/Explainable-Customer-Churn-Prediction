"""Unit tests for inference utility and prediction outputs."""

import pytest
import pandas as pd
from src.predict import ChurnPredictor, get_predictor


@pytest.fixture
def predictor() -> ChurnPredictor:
    """Fixture providing singleton predictor instance."""
    return get_predictor()


@pytest.fixture
def sample_customer() -> dict:
    return {
        "customerID": "TEST-UNIT-01",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 1,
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
        "MonthlyCharges": 95.0,
        "TotalCharges": 95.0,
    }


def test_predict_single_returns_valid_structure(predictor, sample_customer):
    """Test single customer inference produces expected schema and valid probability."""
    res = predictor.predict_single(sample_customer, include_shap=True, log_to_db=False)

    assert "churn_probability" in res
    assert 0.0 <= res["churn_probability"] <= 1.0
    assert res["prediction_label"] in ["Churn", "Retained"]
    assert res["risk_tier"] in ["High", "Medium", "Low"]
    assert "top_shap_contributions" in res
    assert len(res["top_shap_contributions"]) > 0
    assert "retention_recommendations" in res


def test_custom_threshold_effect(predictor, sample_customer):
    """Test custom decision thresholds alter binary classification appropriately."""
    res_low_th = predictor.predict_single(sample_customer, threshold=0.01, include_shap=False, log_to_db=False)
    res_high_th = predictor.predict_single(sample_customer, threshold=0.99, include_shap=False, log_to_db=False)

    assert res_low_th["churn_prediction"] == 1
    assert res_high_th["churn_prediction"] == 0


def test_predict_batch_returns_dataframe(predictor, sample_customer):
    """Test batch prediction produces structured results DataFrame."""
    df_batch = pd.DataFrame([sample_customer, sample_customer])
    scored = predictor.predict_batch(df_batch)

    assert len(scored) == 2
    assert "churn_probability" in scored.columns
    assert "prediction_label" in scored.columns
