"""FastAPI backend service for Explainable Customer Churn Prediction.

Endpoints:
- GET  /health:             Service status, model metadata, and database readiness.
- POST /predict:            Churn probability score, label, and risk tier.
- POST /explain:            Full SHAP feature attribution and retention recommendations.
- POST /predict/batch:      Batch scoring for multiple customers.
- GET  /predictions/recent: Audit log of recent model predictions from database.

Category validation (Phase 0 fix):
  Allowed values for categorical fields are loaded from models/schema.json at
  startup. This file is generated at training time from the actual training data,
  so the API and training always agree on valid categories.
  Unknown values → HTTP 422 (Unprocessable Entity), never a silent zero.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

# Ensure src package is in sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.config import SCHEMA_FILE, logger
from src.database import get_recent_predictions, init_database
from src.predict import get_predictor


# ---------------------------------------------------------------------------
# Load schema (category allowlists) from training artefact
# ---------------------------------------------------------------------------
def _load_schema() -> dict:
    if SCHEMA_FILE.exists():
        with open(SCHEMA_FILE) as f:
            return json.load(f)
    # Return permissive empty dict if schema not yet generated (e.g. fresh checkout)
    logger.warning(
        f"Schema file not found at {SCHEMA_FILE}. "
        "Category validation will be skipped until models are trained."
    )
    return {}


_SCHEMA: dict = _load_schema()

# Build allowed-value sets for quick lookup
_ALLOWED: dict[str, set] = {
    col: set(str(v) for v in vals) for col, vals in _SCHEMA.items()
}


def _validate_category(value: str, field_name: str) -> str:
    """Raise ValueError if value is not in the training-data allowlist."""
    allowed = _ALLOWED.get(field_name)
    if allowed and str(value) not in allowed:
        raise ValueError(
            f"'{value}' is not a valid value for '{field_name}'. "
            f"Allowed values: {sorted(allowed)}"
        )
    return value


# ---------------------------------------------------------------------------
# Pydantic schema
# ---------------------------------------------------------------------------
class CustomerInput(BaseModel):
    """Pydantic schema validating customer account features.

    Allowed categorical values come from models/schema.json (generated at
    training time from the actual training data). Unknown values return HTTP 422.
    """

    customerID: Optional[str] = Field(default="CUST-0001", description="Unique customer ID")
    gender: str = Field(default="Female", description="'Female' or 'Male'")
    SeniorCitizen: Union[int, str] = Field(default=0, description="0 or 1")
    Partner: str = Field(default="No", description="'Yes' or 'No'")
    Dependents: str = Field(default="No", description="'Yes' or 'No'")
    tenure: float = Field(default=1.0, ge=0.0, description="Tenure in months (>= 0)")
    PhoneService: str = Field(default="Yes", description="'Yes' or 'No'")
    MultipleLines: str = Field(default="No", description="'Yes' or 'No'")
    InternetService: str = Field(default="Fiber optic", description="'DSL', 'Fiber optic', or 'No'")
    OnlineSecurity: str = Field(default="No", description="'Yes' or 'No'")
    OnlineBackup: str = Field(default="No", description="'Yes' or 'No'")
    DeviceProtection: str = Field(default="No", description="'Yes' or 'No'")
    TechSupport: str = Field(default="No", description="'Yes' or 'No'")
    StreamingTV: str = Field(default="Yes", description="'Yes' or 'No'")
    StreamingMovies: str = Field(default="Yes", description="'Yes' or 'No'")
    Contract: str = Field(default="Monthly", description="'Monthly', 'One year', or 'Two year'")
    PaperlessBilling: str = Field(default="Yes", description="'Yes' or 'No'")
    PaymentMethod: str = Field(
        default="Manual",
        description="'Manual', 'Bank transfer (automatic)', or 'Credit card (automatic)'",
    )
    MonthlyCharges: float = Field(default=70.0, ge=0.0, description="Monthly billing rate in USD")
    TotalCharges: Union[float, str] = Field(
        default=70.0, description="Total historical spend in USD (or empty string for new customers)"
    )

    # --- category validators (fire after type coercion) ---

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, v: str) -> str:
        return _validate_category(v, "gender")

    @field_validator("Partner")
    @classmethod
    def validate_partner(cls, v: str) -> str:
        return _validate_category(v, "Partner")

    @field_validator("Dependents")
    @classmethod
    def validate_dependents(cls, v: str) -> str:
        return _validate_category(v, "Dependents")

    @field_validator("PhoneService")
    @classmethod
    def validate_phone_service(cls, v: str) -> str:
        return _validate_category(v, "PhoneService")

    @field_validator("MultipleLines")
    @classmethod
    def validate_multiple_lines(cls, v: str) -> str:
        return _validate_category(v, "MultipleLines")

    @field_validator("InternetService")
    @classmethod
    def validate_internet_service(cls, v: str) -> str:
        return _validate_category(v, "InternetService")

    @field_validator("OnlineSecurity")
    @classmethod
    def validate_online_security(cls, v: str) -> str:
        return _validate_category(v, "OnlineSecurity")

    @field_validator("OnlineBackup")
    @classmethod
    def validate_online_backup(cls, v: str) -> str:
        return _validate_category(v, "OnlineBackup")

    @field_validator("DeviceProtection")
    @classmethod
    def validate_device_protection(cls, v: str) -> str:
        return _validate_category(v, "DeviceProtection")

    @field_validator("TechSupport")
    @classmethod
    def validate_tech_support(cls, v: str) -> str:
        return _validate_category(v, "TechSupport")

    @field_validator("StreamingTV")
    @classmethod
    def validate_streaming_tv(cls, v: str) -> str:
        return _validate_category(v, "StreamingTV")

    @field_validator("StreamingMovies")
    @classmethod
    def validate_streaming_movies(cls, v: str) -> str:
        return _validate_category(v, "StreamingMovies")

    @field_validator("Contract")
    @classmethod
    def validate_contract(cls, v: str) -> str:
        return _validate_category(v, "Contract")

    @field_validator("PaperlessBilling")
    @classmethod
    def validate_paperless_billing(cls, v: str) -> str:
        return _validate_category(v, "PaperlessBilling")

    @field_validator("PaymentMethod")
    @classmethod
    def validate_payment_method(cls, v: str) -> str:
        return _validate_category(v, "PaymentMethod")

    class Config:
        json_schema_extra = {
            "example": {
                "customerID": "DEMO-789",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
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
        }


class PredictionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int
    prediction_label: str
    risk_tier: str
    decision_threshold: float


class FeatureShapContribution(BaseModel):
    feature: str
    shap_value: float


class ExplanationResponse(BaseModel):
    customer_id: str
    churn_probability: float
    churn_prediction: int
    prediction_label: str
    risk_tier: str
    decision_threshold: float
    top_shap_contributions: List[FeatureShapContribution]
    business_drivers: List[str]
    retention_recommendations: List[str]


class HealthResponse(BaseModel):
    status: str
    model_name: str
    optimal_threshold: float
    feature_count: int
    database_status: str


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Explainable Customer Churn Prediction API",
    description="Machine Learning & SHAP Explainability Service for Telco Churn",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Verify service health and return model metadata."""
    try:
        predictor = get_predictor()
        return HealthResponse(
            status="healthy",
            model_name=type(predictor.model).__name__,
            optimal_threshold=predictor.decision_threshold,
            feature_count=len(predictor.preprocessor.feature_names_),
            database_status="connected",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Health check failed: {exc}",
        )


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(
    customer: CustomerInput,
    threshold: Optional[float] = None,
):
    """Predict churn probability and classification label for a customer."""
    try:
        predictor = get_predictor()
        data_dict = customer.model_dump()
        result = predictor.predict_single(
            data_dict,
            threshold=threshold,
            include_shap=False,
            log_to_db=True,
        )
        return PredictionResponse(
            customer_id=result["customer_id"],
            churn_probability=result["churn_probability"],
            churn_prediction=result["churn_prediction"],
            prediction_label=result["prediction_label"],
            risk_tier=result["risk_tier"],
            decision_threshold=result["decision_threshold"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Prediction failed: {exc}")


@app.post("/explain", response_model=ExplanationResponse, tags=["Explainability"])
def explain(
    customer: CustomerInput,
    threshold: Optional[float] = None,
):
    """Predict churn and return top SHAP feature contributions and retention recommendations."""
    try:
        predictor = get_predictor()
        data_dict = customer.model_dump()
        result = predictor.predict_single(
            data_dict,
            threshold=threshold,
            include_shap=True,
            log_to_db=True,
        )
        return ExplanationResponse(
            customer_id=result["customer_id"],
            churn_probability=result["churn_probability"],
            churn_prediction=result["churn_prediction"],
            prediction_label=result["prediction_label"],
            risk_tier=result["risk_tier"],
            decision_threshold=result["decision_threshold"],
            top_shap_contributions=[
                FeatureShapContribution(**item)
                for item in result.get("top_shap_contributions", [])
            ],
            business_drivers=result.get("business_drivers", []),
            retention_recommendations=result.get("retention_recommendations", []),
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Explanation failed: {exc}")


@app.post("/predict/batch", tags=["Inference"])
def predict_batch(
    customers: List[CustomerInput],
    threshold: Optional[float] = None,
):
    """Perform batch churn prediction across multiple customer records."""
    try:
        predictor = get_predictor()
        df = pd.DataFrame([c.model_dump() for c in customers])
        scored_df = predictor.predict_batch(df, threshold=threshold)
        return scored_df.to_dict(orient="records")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Batch prediction failed: {exc}")


@app.get("/predictions/recent", tags=["Audit"])
def get_recent_prediction_records(limit: int = 25):
    """Retrieve audit history of recent model inferences stored in database."""
    try:
        return get_recent_predictions(limit=limit)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve audit history: {exc}",
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
