"""Inference utility for single-customer and batch churn prediction with SHAP explanations.

Accepts raw customer attributes (dict or DataFrame), applies fitted preprocessor,
evaluates churn risk using tuned threshold, computes local SHAP feature contributions,
generates plain-language retention tactics, and logs to database.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import DATA_PROCESSED_DIR, MODELS_DIR, TARGET_COLUMN, logger
from src.database import init_database, log_full_prediction
from src.explain import (
    build_explainer,
    build_lime_explainer,
    explain_single_customer_lime,
    generate_retention_recommendations,
    humanize_feature_name,
    translate_drivers_to_business_advice,
)
from src.preprocessing import TelcoPreprocessor


class ChurnPredictor:
    """Inference engine combining preprocessor, model, SHAP, and DB logging."""

    def __init__(
        self,
        model_path: Path | str = MODELS_DIR / "best_model.joblib",
        preprocessor_path: Path | str = MODELS_DIR / "preprocessor.joblib",
        eval_summary_path: Path | str = MODELS_DIR / "evaluation_summary.json",
        thresholds_path: Path | str = MODELS_DIR / "thresholds.json",
        auto_init_db: bool = False,
    ):
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.eval_summary_path = Path(eval_summary_path)
        self.thresholds_path = Path(thresholds_path)

        # Load model and preprocessor
        self.model = joblib.load(self.model_path)
        self.preprocessor = TelcoPreprocessor.load(self.preprocessor_path)
        self.model_version = "RandomForest-v2.0"

        # Load decision threshold from thresholds.json (defaults to 0.57 F1-optimal)
        if self.thresholds_path.exists():
            with open(self.thresholds_path, "r", encoding="utf-8") as f:
                th_data = json.load(f)
                self.decision_threshold = float(th_data.get("optimal_f1_threshold", 0.57))
        elif self.eval_summary_path.exists():
            with open(self.eval_summary_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)
                self.decision_threshold = float(eval_data.get("optimal_f1_threshold", 0.57))
        else:
            self.decision_threshold = 0.57

        self._explainer: Optional[Any] = None
        self._lime_explainer: Optional[Any] = None

        if auto_init_db:
            try:
                init_database()
            except Exception as e:
                logger.warning(f"Could not auto-initialize DB: {e}")

    @property
    def explainer(self) -> Any:
        """Lazily initialize explainer via factory on first request."""
        if self._explainer is None:
            logger.info("Initializing explainer for model...")
            self._explainer = build_explainer(self.model)
        return self._explainer

    @property
    def lime_explainer(self) -> Any:
        """Lazily initialize LIME explainer from training partition."""
        if self._lime_explainer is None:
            train_parquet = DATA_PROCESSED_DIR / "train.parquet"
            if train_parquet.exists():
                logger.info("Initializing LIME explainer from train.parquet background...")
                train_df = pd.read_parquet(train_parquet)
                drop_cols = [TARGET_COLUMN, "data_split"]
                X_train = train_df.drop(columns=[c for c in drop_cols if c in train_df.columns])
                self._lime_explainer = build_lime_explainer(X_train)
            else:
                logger.warning("train.parquet not found; LIME explainer unavailable.")
        return self._lime_explainer

    def predict_single(
        self,
        customer_data: Dict[str, Any],
        threshold: Optional[float] = None,
        include_shap: bool = True,
        include_lime: bool = False,
        log_to_db: bool = True,
    ) -> Dict[str, Any]:
        """Predict churn probability and return explanation for a single customer."""
        th = threshold if threshold is not None else self.decision_threshold
        customer_id = str(customer_data.get("customerID", customer_data.get("customer_id", "ANON_CUSTOMER"))).strip()

        # Convert dict to single-row DataFrame
        df_raw = pd.DataFrame([customer_data])

        # Preprocess features
        X_proc = self.preprocessor.transform(df_raw)

        # Predict probability
        proba = float(self.model.predict_proba(X_proc)[0, 1])
        prediction = int(proba >= th)
        risk_segment = "High" if proba >= 0.70 else "Medium" if proba >= th else "Low"

        response = {
            "customer_id": customer_id,
            "churn_probability": round(proba, 4),
            "churn_prediction": prediction,
            "prediction_label": "Churn" if prediction == 1 else "Retained",
            "risk_segment": risk_segment,
            "risk_tier": risk_segment,  # backwards compatibility
            "decision_threshold": round(th, 4),
            "model_version": self.model_version,
            "top_shap_features": [],
            "lime_explanation": [],
            "recommendations": [],
        }

        shap_for_db = []
        lime_for_db = []
        recs_for_db = []

        if include_shap:
            shap_values = self.explainer(X_proc)
            if len(shap_values.values.shape) == 3:
                vals = shap_values.values[0, :, 1]
            else:
                vals = shap_values.values[0]

            feature_names = X_proc.columns.tolist()
            feature_contributions = [
                {
                    "feature": humanize_feature_name(f),
                    "raw_feature": f,
                    "value": str(X_proc.iloc[0, i]),
                    "shap_value": round(float(v), 4),
                }
                for i, (f, v) in enumerate(zip(feature_names, vals))
            ]
            # Sort by absolute SHAP impact
            feature_contributions = sorted(
                feature_contributions, key=lambda x: abs(x["shap_value"]), reverse=True
            )
            top_shap = feature_contributions[:6]
            response["top_shap_features"] = [
                {
                    "feature": item["feature"],
                    "value": item["value"],
                    "shap_value": item["shap_value"],
                }
                for item in top_shap
            ]
            response["top_shap_contributions"] = [
                {"feature": item["raw_feature"], "shap_value": item["shap_value"]}
                for item in top_shap
            ]

            # Generate targeted retention recommendations
            top_pairs = [(item["raw_feature"], item["shap_value"]) for item in top_shap]
            recs = generate_retention_recommendations(customer_data, top_pairs)
            response["recommendations"] = recs

            # Compatibility fields
            biz_advice = translate_drivers_to_business_advice(top_pairs, customer_data)
            response["business_drivers"] = biz_advice["top_churn_drivers"]
            response["retention_recommendations"] = biz_advice["recommended_retention_actions"]

            shap_for_db = response["top_shap_features"]
            recs_for_db = recs

        if include_lime and self.lime_explainer is not None:
            try:
                lime_dict = explain_single_customer_lime(
                    self.model,
                    self.lime_explainer,
                    X_proc.iloc[0].values,
                    num_features=6,
                )
                lime_records = [
                    {"feature_rule": rule, "weight": round(float(weight), 4)}
                    for rule, weight in lime_dict.items()
                ]
                response["lime_explanation"] = lime_records
                lime_for_db = lime_records
            except Exception as e:
                logger.warning(f"Could not generate LIME explanation: {e}")

        if log_to_db:
            try:
                log_full_prediction(
                    customer_id=customer_id,
                    probability=proba,
                    label=prediction,
                    threshold=th,
                    risk_segment=risk_segment,
                    model_version=self.model_version,
                    shap_contributions=shap_for_db,
                    lime_contributions=lime_for_db,
                    recommendations=recs_for_db,
                )
            except Exception as e:
                logger.warning(f"Could not log prediction to database: {e}")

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
                "risk_segment": ["High" if p >= 0.70 else "Medium" if p >= th else "Low" for p in probas],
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
