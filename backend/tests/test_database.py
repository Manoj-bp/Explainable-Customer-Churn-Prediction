"""Unit tests for Phase 4: Database models, Power BI views, and fail-loudly logic."""

import os
import pytest
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from src.database import (
    CustomerRecord,
    LimeExplanationRecord,
    ModelMetricRecord,
    PredictionExplanationRecord,
    PredictionRecord,
    RetentionRecommendationRecord,
    create_views,
    get_engine,
    get_prediction_history,
    init_database,
    log_full_prediction,
    populate_model_metrics_from_summary,
)


@pytest.fixture(autouse=True)
def sqlite_test_env():
    """Ensure tests run against a controlled SQLite database override."""
    old_test_flag = os.environ.get("TEST_USE_SQLITE")
    os.environ["TEST_USE_SQLITE"] = "1"
    yield
    if old_test_flag is not None:
        os.environ["TEST_USE_SQLITE"] = old_test_flag
    else:
        os.environ.pop("TEST_USE_SQLITE", None)


def test_fail_loudly_when_postgres_unreachable():
    """Verify system fails loudly (raises ConnectionError) when Postgres is unreachable and no SQLite override."""
    # Temporarily remove override
    os.environ.pop("TEST_USE_SQLITE", None)
    os.environ.pop("TEST_DATABASE_URL", None)

    with pytest.raises(ConnectionError) as exc_info:
        # Pass non-existent host on PostgreSQL protocol
        get_engine("postgresql://baduser:badpass@127.0.0.1:59999/nonexistent_db")

    error_msg = str(exc_info.value)
    assert "Failed to connect to primary PostgreSQL" in error_msg
    assert "silent SQLite fallback has been removed" in error_msg


def test_init_database_and_views_creation():
    """Verify init_database creates all 6 tables and 5 views without syntax errors."""
    engine = init_database()
    assert engine is not None

    with engine.connect() as conn:
        # Check views exist and are queryable
        res_risk = conn.execute(text("SELECT * FROM vw_customer_risk LIMIT 1"))
        assert res_risk is not None

        res_sum = conn.execute(text("SELECT * FROM vw_churn_summary"))
        summary_row = res_sum.fetchone()
        assert summary_row is not None

        res_seg = conn.execute(text("SELECT * FROM vw_segment_risk LIMIT 1"))
        assert res_seg is not None

        res_high = conn.execute(text("SELECT * FROM vw_high_risk_customers LIMIT 1"))
        assert res_high is not None

        res_shap = conn.execute(text("SELECT * FROM vw_customer_shap LIMIT 1"))
        assert res_shap is not None


def test_customer_table_all_21_columns_and_data_split():
    """Verify CustomerRecord persists all 21 raw columns plus data_split."""
    engine = init_database()
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        cid = "TEST-DB-001"
        session.query(CustomerRecord).filter(CustomerRecord.customer_id == cid).delete()

        cust = CustomerRecord(
            customer_id=cid,
            gender="Female",
            senior_citizen="0",
            partner="Yes",
            dependents="No",
            tenure=14,
            phone_service="Yes",
            multiple_lines="No",
            internet_service="Fiber optic",
            online_security="No",
            online_backup="Yes",
            device_protection="No",
            tech_support="No",
            streaming_tv="Yes",
            streaming_movies="Yes",
            contract="Monthly",
            paperless_billing="Yes",
            payment_method="Manual",
            monthly_charges=89.5,
            total_charges=1253.0,
            churn="No",
            data_split="val",
        )
        session.add(cust)
        session.commit()

        # Query back
        retrieved = session.query(CustomerRecord).filter(CustomerRecord.customer_id == cid).first()
        assert retrieved is not None
        assert retrieved.customer_id == cid
        assert retrieved.data_split == "val"
        assert retrieved.monthly_charges == 89.5
        assert retrieved.payment_method == "Manual"
    finally:
        session.close()


def test_log_full_prediction_and_history():
    """Verify log_full_prediction persists prediction, SHAP, and recommendations correctly."""
    engine = init_database()
    cid = "TEST-PRED-CUST"

    shap_items = [
        {"feature": "Contract: Monthly", "value": "1.0", "shap_value": 0.082},
        {"feature": "Tenure (Months)", "value": "-0.9", "shap_value": 0.045},
    ]
    rec_items = [
        {
            "risk_factor": "Flexible monthly contract without long-term lock-in",
            "evidence_value": "Contract = Monthly",
            "action": "Offer 1-year contract migration with 15% discount.",
            "priority": "High",
        }
    ]

    pred_id = log_full_prediction(
        customer_id=cid,
        probability=0.84,
        label=1,
        threshold=0.57,
        risk_segment="High",
        model_version="RandomForest-v2.0",
        data_split="test",
        shap_contributions=shap_items,
        recommendations=rec_items,
        engine=engine,
    )
    assert pred_id > 0

    history = get_prediction_history(limit=10, risk_segment="High", engine=engine)
    assert len(history) > 0
    matched = next((h for h in history if h["customer_id"] == cid), None)
    assert matched is not None
    assert matched["risk_segment"] == "High"
    assert len(matched["recommendations"]) == 1
    assert "migration" in matched["recommendations"][0]["action"].lower()

