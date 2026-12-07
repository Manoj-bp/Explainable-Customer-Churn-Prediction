"""Batch scoring pipeline for customer base.

Phase 4 requirements:
- Loads customers from partitions (preserving ALL 21 raw columns + data_split).
- Seeds / refreshes 'customers' table in database.
- Scores every customer using serialized pipeline and validation-selected decision threshold.
- Stores predictions, top SHAP drivers, and targeted business recommendations.
- Computes and stores LIME explanations for the top 200 high-risk customers only.
- Marks 'data_split' on every prediction record.
- Populates model_metrics repository.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sqlalchemy.orm import sessionmaker

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import DATA_PROCESSED_DIR, MODELS_DIR, logger
from src.database import (
    CustomerRecord,
    LimeExplanationRecord,
    ModelMetricRecord,
    PredictionExplanationRecord,
    PredictionRecord,
    RetentionRecommendationRecord,
    get_engine,
    init_database,
    populate_model_metrics_from_summary,
)
from src.explain import (
    build_explainer,
    build_lime_explainer,
    explain_single_customer_lime,
    generate_retention_recommendations,
    get_shap_explanation,
    humanize_feature_name,
)
from src.preprocessing import TelcoPreprocessor


def seed_customers_table(session, raw_df: pd.DataFrame) -> int:
    """Populate 'customers' table with all 21 raw features + data_split."""
    logger.info(f"Seeding 'customers' table with {len(raw_df)} customer records...")
    # Clean existing records
    session.query(CustomerRecord).delete()

    records = []
    for _, row in raw_df.iterrows():
        tc_val = row.get("TotalCharges")
        try:
            tc_float = float(tc_val) if pd.notna(tc_val) and str(tc_val).strip() != "" else 0.0
        except ValueError:
            tc_float = 0.0

        records.append(
            CustomerRecord(
                customer_id=str(row["customerID"]).strip(),
                gender=str(row.get("gender", "")),
                senior_citizen=str(row.get("SeniorCitizen", "0")),
                partner=str(row.get("Partner", "No")),
                dependents=str(row.get("Dependents", "No")),
                tenure=int(row.get("tenure", 0)),
                phone_service=str(row.get("PhoneService", "Yes")),
                multiple_lines=str(row.get("MultipleLines", "No")),
                internet_service=str(row.get("InternetService", "No")),
                online_security=str(row.get("OnlineSecurity", "No")),
                online_backup=str(row.get("OnlineBackup", "No")),
                device_protection=str(row.get("DeviceProtection", "No")),
                tech_support=str(row.get("TechSupport", "No")),
                streaming_tv=str(row.get("StreamingTV", "No")),
                streaming_movies=str(row.get("StreamingMovies", "No")),
                contract=str(row.get("Contract", "Monthly")),
                paperless_billing=str(row.get("PaperlessBilling", "No")),
                payment_method=str(row.get("PaymentMethod", "Manual")),
                monthly_charges=float(row.get("MonthlyCharges", 0.0)),
                total_charges=tc_float,
                churn=str(row.get("Churn", "")),
                data_split=str(row.get("data_split", "train")),
            )
        )

    session.bulk_save_objects(records)
    session.commit()
    logger.info(f"Seeded {len(records)} customers successfully.")
    return len(records)


def run_batch_scoring(lime_high_risk_limit: int = 200):
    """Score all customers and persist predictions, SHAP, recommendations, and LIME."""
    logger.info("Starting Batch Customer Scoring Pipeline...")
    engine = init_database()
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        # 1. Load full customer base across splits
        train_raw = pd.read_parquet(DATA_PROCESSED_DIR / "raw_train.parquet")
        val_raw = pd.read_parquet(DATA_PROCESSED_DIR / "raw_val.parquet")
        test_raw = pd.read_parquet(DATA_PROCESSED_DIR / "raw_test.parquet")
        all_raw = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)

        seed_customers_table(session, all_raw)

        # 2. Load model, preprocessor, and thresholds
        model = joblib.load(MODELS_DIR / "best_model.joblib")
        preprocessor = TelcoPreprocessor.load(MODELS_DIR / "preprocessor.joblib")

        with open(MODELS_DIR / "thresholds.json", "r", encoding="utf-8") as f:
            thresholds_data = json.load(f)
        optimal_threshold = float(thresholds_data.get("optimal_f1_threshold", 0.57))

        logger.info(f"Loaded model: {type(model).__name__}, threshold: {optimal_threshold}")

        # 3. Transform features and predict
        drop_cols = ["customerID", "Churn", "data_split"]
        feature_df = all_raw.drop(columns=[c for c in drop_cols if c in all_raw.columns])
        X_proc = preprocessor.transform(feature_df)

        probas = model.predict_proba(X_proc)[:, 1]
        preds = (probas >= optimal_threshold).astype(int)

        # Assign risk segments
        risk_segments = []
        for p in probas:
            if p >= 0.70:
                risk_segments.append("High")
            elif p >= optimal_threshold:
                risk_segments.append("Medium")
            else:
                risk_segments.append("Low")

        # Clean existing prediction tables
        session.query(RetentionRecommendationRecord).delete()
        session.query(LimeExplanationRecord).delete()
        session.query(PredictionExplanationRecord).delete()
        session.query(PredictionRecord).delete()
        session.commit()

        # 4. Insert Prediction Records
        logger.info(f"Inserting predictions for {len(all_raw)} customers...")
        pred_objects = []
        for i, row in all_raw.iterrows():
            pred_objects.append(
                PredictionRecord(
                    customer_id=str(row["customerID"]).strip(),
                    data_split=str(row.get("data_split", "train")),
                    probability=round(float(probas[i]), 4),
                    label=int(preds[i]),
                    threshold=optimal_threshold,
                    risk_segment=risk_segments[i],
                    model_version="RandomForest-v2.0",
                )
            )
        session.bulk_save_objects(pred_objects)
        session.commit()

        # Map customer_id -> prediction_id
        pred_map = {
            r.customer_id: r.id
            for r in session.query(PredictionRecord.customer_id, PredictionRecord.id).all()
        }

        # 5. Compute SHAP explanations (TreeExplainer)
        logger.info("Computing SHAP explanations for all scored customers...")
        explainer = build_explainer(model)
        shap_explanation = get_shap_explanation(explainer, X_proc)
        feature_names = X_proc.columns.tolist()

        shap_records = []
        rec_records = []

        for i, row in all_raw.iterrows():
            cid = str(row["customerID"]).strip()
            pid = pred_map.get(cid)
            customer_dict = row.to_dict()

            shap_vals = shap_explanation.values[i]
            # Top 5 features by absolute SHAP value
            top_feat_indices = np.argsort(np.abs(shap_vals))[::-1][:5]
            shap_contributions = []

            for rank, feat_idx in enumerate(top_feat_indices, start=1):
                f_name = feature_names[feat_idx]
                f_val = str(X_proc.iloc[i, feat_idx])
                s_val = float(shap_vals[feat_idx])
                shap_contributions.append((f_name, s_val))

                shap_records.append(
                    PredictionExplanationRecord(
                        prediction_id=pid,
                        customer_id=cid,
                        feature=humanize_feature_name(f_name),
                        value=f_val,
                        shap_value=round(s_val, 4),
                        rank=rank,
                    )
                )

            # Recommendations
            recs = generate_retention_recommendations(customer_dict, shap_contributions)
            for rec in recs:
                rec_records.append(
                    RetentionRecommendationRecord(
                        prediction_id=pid,
                        customer_id=cid,
                        risk_factor=rec["risk_factor"],
                        evidence_value=rec["evidence_value"],
                        action=rec["action"],
                        priority=rec["priority"],
                    )
                )

        session.bulk_save_objects(shap_records)
        session.bulk_save_objects(rec_records)
        session.commit()
        logger.info(f"Saved {len(shap_records)} SHAP attributions and {len(rec_records)} retention recommendations.")

        # 6. LIME Explanations for Top 200 High-Risk Customers Only
        logger.info(f"Computing LIME explanations for top {lime_high_risk_limit} high-risk customers...")
        high_risk_indices = [idx for idx, seg in enumerate(risk_segments) if seg == "High"]
        # Sort high-risk customers by probability descending
        high_risk_indices.sort(key=lambda idx: probas[idx], reverse=True)
        lime_target_indices = high_risk_indices[:lime_high_risk_limit]

        # Use training background
        train_proc = preprocessor.transform(train_raw.drop(columns=[c for c in drop_cols if c in train_raw.columns]))
        lime_explainer = build_lime_explainer(train_proc)

        lime_records = []
        for idx in lime_target_indices:
            cid = str(all_raw.iloc[idx]["customerID"]).strip()
            pid = pred_map.get(cid)
            customer_vec = X_proc.iloc[idx].values

            lime_dict = explain_single_customer_lime(model, lime_explainer, customer_vec, num_features=5)
            for rank, (rule, weight) in enumerate(lime_dict.items(), start=1):
                lime_records.append(
                    LimeExplanationRecord(
                        prediction_id=pid,
                        customer_id=cid,
                        feature_rule=rule,
                        weight=round(float(weight), 4),
                        rank=rank,
                    )
                )

        session.bulk_save_objects(lime_records)
        session.commit()
        logger.info(f"Saved {len(lime_records)} LIME records across top {len(lime_target_indices)} high-risk customers.")

        # 7. Model Metrics Population
        populate_model_metrics_from_summary(engine)

        # 8. Summary statistics
        total_cust = len(all_raw)
        high_cnt = sum(1 for s in risk_segments if s == "High")
        med_cnt = sum(1 for s in risk_segments if s == "Medium")
        low_cnt = sum(1 for s in risk_segments if s == "Low")

        print("\n=== Batch Scoring Pipeline Execution Complete ===")
        print(f"Total Customers Processed: {total_cust}")
        print(f"  - High Risk (>=0.70):   {high_cnt} ({high_cnt/total_cust:.1%})")
        print(f"  - Medium Risk (>=0.57): {med_cnt} ({med_cnt/total_cust:.1%})")
        print(f"  - Low Risk (<0.57):      {low_cnt} ({low_cnt/total_cust:.1%})")
        print(f"Stored Records in Database:")
        print(f"  - customers: {session.query(CustomerRecord).count()}")
        print(f"  - predictions: {session.query(PredictionRecord).count()}")
        print(f"  - prediction_explanations: {session.query(PredictionExplanationRecord).count()}")
        print(f"  - retention_recommendations: {session.query(RetentionRecommendationRecord).count()}")
        print(f"  - lime_explanations (top 200 high-risk): {session.query(LimeExplanationRecord).count()}")
        print(f"  - model_metrics: {session.query(ModelMetricRecord).count()}")

    finally:
        session.close()


if __name__ == "__main__":
    # If PostgreSQL is not configured, permit TEST_USE_SQLITE=1 for local execution
    if not os.getenv("DATABASE_URL"):
        os.environ["TEST_USE_SQLITE"] = "1"
    run_batch_scoring()

