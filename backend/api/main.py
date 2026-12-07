"""FastAPI backend service for Explainable Customer Churn Prediction.

Endpoints:
- GET  /health:              Service health status, model metadata, database readiness.
- POST /predict:             Standardized churn probability score, risk tier, decision threshold.
- POST /explain:             Standardized response with local SHAP feature attributions and recommendations.
- POST /predict/batch:       Batch scoring across multiple customer instances.
- GET  /predictions/recent:  Audit log of recent model predictions from database.
- GET  /predictions/history: Filterable historical predictions with risk segments and recommendations.
- GET  /model/metrics:       Model performance benchmarks, threshold regimes, and evaluation curves.

Category validation:
  Allowed values for categorical fields are loaded from backend/models/schema.json at
  startup. Unknown values return HTTP 422 (Unprocessable Entity), never a silent prediction.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from typing import Any, AsyncIterator, Dict, List, Optional, Union

import pandas as pd

# Ensure the backend src package is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from src.config import MODELS_DIR, SCHEMA_FILE, logger
from src.database import get_customer_by_id, get_engine, get_prediction_history, get_recent_predictions, init_database
from src.predict import get_predictor


def customer_record_to_model_dict(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Convert database CustomerRecord dictionary into model input dictionary."""
    try:
        sc = int(rec.get("senior_citizen", 0))
    except (ValueError, TypeError):
        sc = 0
    try:
        tenure = float(rec.get("tenure", 0))
    except (ValueError, TypeError):
        tenure = 0.0
    try:
        mc = float(rec.get("monthly_charges", 0.0))
    except (ValueError, TypeError):
        mc = 0.0
    tc_val = rec.get("total_charges")
    try:
        tc = float(tc_val) if tc_val is not None else 0.0
    except (ValueError, TypeError):
        tc = 0.0

    return {
        "customerID": str(rec.get("customer_id", "CUST-UNKNOWN")).strip(),
        "gender": str(rec.get("gender", "Female")),
        "SeniorCitizen": sc,
        "Partner": str(rec.get("partner", "No")),
        "Dependents": str(rec.get("dependents", "No")),
        "tenure": tenure,
        "PhoneService": str(rec.get("phone_service", "Yes")),
        "MultipleLines": str(rec.get("multiple_lines", "No")),
        "InternetService": str(rec.get("internet_service", "No")),
        "OnlineSecurity": str(rec.get("online_security", "No")),
        "OnlineBackup": str(rec.get("online_backup", "No")),
        "DeviceProtection": str(rec.get("device_protection", "No")),
        "TechSupport": str(rec.get("tech_support", "No")),
        "StreamingTV": str(rec.get("streaming_tv", "No")),
        "StreamingMovies": str(rec.get("streaming_movies", "No")),
        "Contract": str(rec.get("contract", "Monthly")),
        "PaperlessBilling": str(rec.get("paperless_billing", "Yes")),
        "PaymentMethod": str(rec.get("payment_method", "Manual")),
        "MonthlyCharges": mc,
        "TotalCharges": tc,
    }


# ---------------------------------------------------------------------------
# Load schema (category allowlists) from training artefact
# ---------------------------------------------------------------------------
def _load_schema() -> dict:
    if SCHEMA_FILE.exists():
        with open(SCHEMA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    logger.warning(f"Schema file not found at {SCHEMA_FILE}.")
    return {}


_SCHEMA: dict = _load_schema()
_ALLOWED: dict[str, set] = {
    col: set(str(v) for v in vals) for col, vals in _SCHEMA.items()
}


def _validate_category(value: str, field_name: str) -> str:
    """Raise ValueError if value is not in training-data allowlist."""
    allowed = _ALLOWED.get(field_name)
    if allowed and str(value) not in allowed:
        raise ValueError(
            f"'{value}' is not a valid value for '{field_name}'. "
            f"Allowed values: {sorted(allowed)}"
        )
    return value


# ---------------------------------------------------------------------------
# Pydantic Input Schemas
# ---------------------------------------------------------------------------
class CustomerInput(BaseModel):
    """Pydantic schema validating customer account features.

    Allowed categorical values come from backend/models/schema.json.
    Unknown categories raise HTTP 422 Unprocessable Entity.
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

    # Category field validators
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

    model_config = {
        "json_schema_extra": {
            "example": {
                "customerID": "CUST-7788",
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
                "PaymentMethod": "Manual",
                "MonthlyCharges": 89.85,
                "TotalCharges": 179.70,
            }
        }
    }


# ---------------------------------------------------------------------------
# Standardized Unified Response Schema (Phase 4 Requirement)
# ---------------------------------------------------------------------------
class ChurnPredictionResponse(BaseModel):
    """Unified standardized response schema for /predict and /explain."""

    customer_id: str
    churn_probability: float
    churn_prediction: int
    prediction_label: str
    risk_segment: str
    decision_threshold: float
    model_version: str
    customer_profile: Optional[Dict[str, Any]] = None
    top_shap_features: Optional[List[Dict[str, Any]]] = None
    lime_explanation: Optional[List[Dict[str, Any]]] = None
    recommendations: Optional[List[Dict[str, Any]]] = None

    # Backward compatibility aliases
    risk_tier: Optional[str] = None
    top_shap_contributions: Optional[List[Dict[str, Any]]] = None
    business_drivers: Optional[List[str]] = None
    retention_recommendations: Optional[List[str]] = None


# Legacy response class aliases for backward compatibility with existing tests
PredictionResponse = ChurnPredictionResponse
ExplanationResponse = ChurnPredictionResponse


class HealthResponse(BaseModel):
    status: str
    model_name: str
    optimal_threshold: float
    feature_count: int
    database_status: str


# ---------------------------------------------------------------------------
# FastAPI Application Configuration
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    init_database()
    yield


app = FastAPI(
    title="Explainable Customer Churn Prediction API",
    description="Enterprise Machine Learning & Explainable AI Service for Telco Churn",
    version="2.0.0",
    lifespan=lifespan,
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
    """Verify service health, loaded model version, and database connectivity."""
    try:
        predictor = get_predictor()
        # Verify db readiness
        try:
            get_engine()
            db_status = "connected"
        except Exception as e:
            db_status = f"unreachable: {e}"

        return HealthResponse(
            status="healthy",
            model_name=type(predictor.model).__name__,
            optimal_threshold=predictor.decision_threshold,
            feature_count=len(predictor.preprocessor.feature_names_),
            database_status=db_status,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Health check failed: {exc}",
        )


@app.post("/predict", response_model=ChurnPredictionResponse, tags=["Inference"])
def predict(
    customer: CustomerInput,
    threshold: Optional[float] = None,
):
    """Predict churn probability and classification label for a single customer."""
    try:
        predictor = get_predictor()
        data_dict = customer.model_dump()
        result = predictor.predict_single(
            data_dict,
            threshold=threshold,
            include_shap=False,
            log_to_db=True,
        )
        return ChurnPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Prediction failed: {exc}")


def resolve_customer_profile(customer_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve customer record from PostgreSQL, local SQLite, or raw dataset."""
    clean_id = str(customer_id).strip()
    # 1. Try database (PostgreSQL or local SQLite fallback)
    try:
        cust = get_customer_by_id(clean_id)
        if cust:
            return cust
    except Exception as exc:
        logger.warning(f"Database lookup failed for {clean_id}: {exc}")

    # 2. Try raw dataset
    try:
        from src.config import DATA_RAW_DIR
        csv_file = DATA_RAW_DIR / "TelecomCustomerChurn_01.csv"
        if csv_file.exists():
            df_raw = pd.read_csv(csv_file)
            match = df_raw[df_raw["customerID"].astype(str).str.strip() == clean_id]
            if not match.empty:
                row = match.iloc[0]
                tc_val = row.get("TotalCharges")
                try:
                    tc = float(tc_val) if pd.notna(tc_val) and str(tc_val).strip() != "" else 0.0
                except ValueError:
                    tc = 0.0

                return {
                    "customer_id": clean_id,
                    "gender": str(row.get("gender", "Female")),
                    "senior_citizen": str(row.get("SeniorCitizen", "0")),
                    "partner": str(row.get("Partner", "No")),
                    "dependents": str(row.get("Dependents", "No")),
                    "tenure": int(row.get("tenure", 0)),
                    "phone_service": str(row.get("PhoneService", "Yes")),
                    "multiple_lines": str(row.get("MultipleLines", "No")),
                    "internet_service": str(row.get("InternetService", "No")),
                    "online_security": str(row.get("OnlineSecurity", "No")),
                    "online_backup": str(row.get("OnlineBackup", "No")),
                    "device_protection": str(row.get("DeviceProtection", "No")),
                    "tech_support": str(row.get("TechSupport", "No")),
                    "streaming_tv": str(row.get("StreamingTV", "No")),
                    "streaming_movies": str(row.get("StreamingMovies", "No")),
                    "contract": str(row.get("Contract", "Monthly")),
                    "paperless_billing": str(row.get("PaperlessBilling", "Yes")),
                    "payment_method": str(row.get("PaymentMethod", "Manual")),
                    "monthly_charges": float(row.get("MonthlyCharges", 0.0)),
                    "total_charges": tc,
                    "churn": str(row.get("Churn", "")),
                    "data_split": "train",
                    "created_at": None,
                }
    except Exception as exc:
        logger.warning(f"Raw CSV fallback lookup failed: {exc}")

    return None


@app.get("/customers/{customer_id}", tags=["Customer"])
def get_customer(customer_id: str):
    """Retrieve raw customer profile from database by Customer ID."""
    clean_id = str(customer_id).strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Customer ID must not be empty.",
        )
    cust = resolve_customer_profile(clean_id)
    if not cust:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer ID not found. Please verify the ID or add a new customer profile.",
        )
    return cust


@app.post("/predict/{customer_id}", response_model=ChurnPredictionResponse, tags=["Inference"])
def predict_by_customer_id(
    customer_id: str,
    threshold: Optional[float] = None,
    include_lime: bool = True,
):
    """Fetch customer from database, score using trained pipeline, return SHAP, LIME, and retention recommendations."""
    clean_id = str(customer_id).strip()
    if not clean_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Customer ID must not be empty.",
        )
    cust = resolve_customer_profile(clean_id)
    if not cust:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer ID not found. Please verify the ID or add a new customer profile.",
        )

    model_input = customer_record_to_model_dict(cust)
    predictor = get_predictor()
    try:
        result = predictor.predict_single(
            model_input,
            threshold=threshold,
            include_shap=True,
            include_lime=include_lime,
            log_to_db=True,
        )
        result["customer_profile"] = cust
        return ChurnPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        logger.error(f"Inference error for customer {clean_id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction pipeline error: {exc}",
        )


@app.post("/explain", response_model=ChurnPredictionResponse, tags=["Explainability"])
def explain(
    customer: CustomerInput,
    threshold: Optional[float] = None,
):
    """Predict churn and return top SHAP attributions and targeted retention actions."""
    try:
        predictor = get_predictor()
        data_dict = customer.model_dump()
        result = predictor.predict_single(
            data_dict,
            threshold=threshold,
            include_shap=True,
            log_to_db=True,
        )
        return ChurnPredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Explanation failed: {exc}")


@app.post("/predict/batch", tags=["Inference"])
def predict_batch(
    customers: List[CustomerInput],
    threshold: Optional[float] = None,
):
    """Batch scoring for multiple customer instances."""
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


@app.get("/predictions/history", tags=["Audit"])
def get_historical_predictions(
    limit: int = 50,
    risk_segment: Optional[str] = None,
):
    """Query prediction history with risk segment filter and structured recommendations."""
    try:
        segment_filter = risk_segment if isinstance(risk_segment, str) else None
        limit_val = int(limit) if isinstance(limit, (int, float, str)) and str(limit).isdigit() else 50
        return get_prediction_history(limit=limit_val, risk_segment=segment_filter)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve prediction history: {exc}",
        )


@app.get("/model/metrics", tags=["Model"])
def get_metrics():
    """Retrieve model evaluation summary, thresholds, and performance metrics."""
    eval_file = MODELS_DIR / "evaluation_summary.json"
    tuning_file = MODELS_DIR / "tuning_results.json"
    training_file = MODELS_DIR / "training_summary.json"

    metrics_payload = {}
    if eval_file.exists():
        with open(eval_file, "r", encoding="utf-8") as f:
            metrics_payload["evaluation"] = json.load(f)
    if tuning_file.exists():
        with open(tuning_file, "r", encoding="utf-8") as f:
            metrics_payload["tuning"] = json.load(f)
    if training_file.exists():
        with open(training_file, "r", encoding="utf-8") as f:
            metrics_payload["training"] = json.load(f)

    if not metrics_payload:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model metrics artifacts not found.",
        )
    return metrics_payload


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="127.0.0.1", port=8000, reload=False)
