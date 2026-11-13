"""Inference utility for single-customer and batch churn prediction with SHAP explanations.

Accepts raw customer attributes (dict or DataFrame), applies fitted preprocessor,
evaluates churn risk using tuned threshold, computes local SHAP feature contributions,
generates plain-language retention tactics, and logs to database.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import MODELS_DIR, logger
from src.database import init_database, log_prediction
from src.explain import translate_drivers_to_business_advice
from src.preprocessing import TelcoPreprocessor


class ChurnPredictor:
    """Production-style inference engine combining preprocessor, model, SHAP, and DB logging."""

    def __init__(
        self,
        model_path: Path | str = MODELS_DIR / "best_model.joblib",
        preprocessor_path: Path | str = MODELS_DIR / "preprocessor.joblib",
        eval_summary_path: Path | str = MODELS_DIR / "evaluation_summary.json",
        auto_init_db: bool = True,
    ):
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.eval_summary_path = Path(eval_summary_path)

        # Load model and preprocessor
        self.model = joblib.load(self.model_path)
        self.preprocessor = TelcoPreprocessor.load(self.preprocessor_path)

        # Load optimal decision threshold from evaluation summary (defaults to 0.48)
        if self.eval_summary_path.exists():
            with open(self.eval_summary_path, "r") as f:
                eval_data = json.load(f)
                self.decision_threshold = float(eval_data.get("optimal_f1_threshold", 0.48))
        else:
            self.decision_threshold = 0.48

        # Lazy TreeExplainer initialization for fast startup and instant inference
        self._explainer: Optional[shap.TreeExplainer] = None

        if auto_init_db:
            init_database()

    @property
    def explainer(self) -> shap.TreeExplainer:
        """Lazily initialize TreeExplainer on first explanation request."""
        if self._explainer is None:
            logger.info("Initializing SHAP TreeExplainer on model...")
            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def predict_single(
        self,
        customer_data: Dict[str, Any],
        threshold: Optional[float] = None,
        include_shap: bool = True,
        log_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Predict churn probability and return explanation for a single customer.

        Args:
            customer_data: Dict of raw customer features.
            threshold: Optional custom decision threshold.
            include_shap: If True, calculates local SHAP feature attributions.
            log_to_db: If True, logs inference to SQLAlchemy database.

        Returns:
            Structured prediction dictionary.
        """
        th = threshold if threshold is not None else self.decision_threshold
        customer_id = str(customer_data.get("customerID", customer_data.get("customer_id", "ANON_CUSTOMER")))

        # Convert dict to single-row DataFrame
        df_raw = pd.DataFrame([customer_data])

        # Preprocess features
        X_proc = self.preprocessor.transform(df_raw)

        # Predict probability
        proba = float(self.model.predict_proba(X_proc)[0, 1])
        prediction = int(proba >= th)
        risk_tier = "High" if proba >= 0.70 else "Medium" if proba >= th else "Low"

        response = {
            "customer_id": customer_id,
            "churn_probability": round(proba, 4),
            "churn_prediction": prediction,
            "prediction_label": "Churn" if prediction == 1 else "Retained",
            "risk_tier": risk_tier,
            "decision_threshold": round(th, 4),
        }

        top_drivers_list = []
        action_text = ""

        if include_shap:
            # Calculate SHAP values
            shap_values = self.explainer(X_proc)
            if len(shap_values.values.shape) == 3:
                vals = shap_values.values[0, :, 1]
            else:
                vals = shap_values.values[0]

            feature_names = X_proc.columns.tolist()
            feature_contributions = [
                {"feature": f, "shap_value": round(float(v), 4)}
                for f, v in zip(feature_names, vals)
            ]
            # Sort by absolute SHAP impact
            feature_contributions = sorted(
                feature_contributions, key=lambda x: abs(x["shap_value"]), reverse=True
            )
            response["top_shap_contributions"] = feature_contributions[:8]

            # Generate plain language business recommendations
            top_pairs = [(item["feature"], item["shap_value"]) for item in feature_contributions[:6]]
            biz_advice = translate_drivers_to_business_advice(top_pairs)
            response["business_drivers"] = biz_advice["top_churn_drivers"]
            response["retention_recommendations"] = biz_advice["recommended_retention_actions"]

            top_drivers_list = [item["feature"] for item in feature_contributions[:3]]
            if biz_advice["recommended_retention_actions"]:
                action_text = biz_advice["recommended_retention_actions"][0]

        if log_to_db:
            log_prediction(
                customer_id=customer_id,
                churn_probability=proba,
                churn_prediction=prediction,
                decision_threshold=th,
                top_drivers=top_drivers_list,
                recommended_action=action_text,
            )

        return response

    def predict_batch(
        self,
        df_customers: pd.DataFrame,
        threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """Score a batch DataFrame of customer records."""
        th = threshold if threshold is not None else self.decision_threshold
        df_copy = df_customers.copy()

        # Handle ID column if present
        id_series = None
        if "customerID" in df_copy.columns:
            id_series = df_copy["customerID"]
        elif "customer_id" in df_copy.columns:
            id_series = df_copy["customer_id"]

        X_proc = self.preprocessor.transform(df_copy)
        probas = self.model.predict_proba(X_proc)[:, 1]
        preds = (probas >= th).astype(int)

        result_df = pd.DataFrame(
            {
                "churn_probability": np.round(probas, 4),
                "churn_prediction": preds,
                "prediction_label": ["Churn" if p == 1 else "Retained" for p in preds],
            }
        )
        if id_series is not None:
            result_df.insert(0, "customerID", id_series.values)

        return result_df


_global_predictor: Optional[ChurnPredictor] = None


def get_predictor() -> ChurnPredictor:
    """Singleton getter for ChurnPredictor instance."""
    global _global_predictor
    if _global_predictor is None:
        _global_predictor = ChurnPredictor()
    return _global_predictor


def predict_churn(
    customer_dict: Dict[str, Any],
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Convenience function for single customer inference."""
    predictor = get_predictor()
    return predictor.predict_single(customer_dict, threshold=threshold)


if __name__ == "__main__":
    sample_customer = {
        "customerID": "CUST-9999",
        "gender": "Female",
        "SeniorCitizen": "0",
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
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.85,
        "TotalCharges": 179.70,
    }

    result = predict_churn(sample_customer)
    print("\n=== Single Customer Inference Output ===")
    print(f"Customer:    {result['customer_id']}")
    print(f"Probability: {result['churn_probability']:.1%}")
    print(f"Prediction:  {result['prediction_label']} (Tier: {result['risk_tier']})")
    print(f"Threshold:   {result['decision_threshold']}")
    print("\nTop SHAP Drivers:")
    for c in result.get("top_shap_contributions", [])[:4]:
        print(f"  - {c['feature']}: {c['shap_value']:+.4f}")
    print("\nRecommended Retention Actions:")
    for act in result.get("retention_recommendations", []):
        print(f"  -> {act}")
