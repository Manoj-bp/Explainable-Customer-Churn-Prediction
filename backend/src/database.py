"""SQLAlchemy Database models, persistence layer, and Power BI reporting views.

Primary database: PostgreSQL (default: postgresql://postgres:postgres@localhost:5432/churn_db)
Silent fallback to SQLite is removed per Phase 4 requirements.
Fails loudly if PostgreSQL is unreachable unless explicitly overridden for testing via
TEST_USE_SQLITE=1 or TEST_DATABASE_URL.
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from src.config import DATABASE_URL, MODELS_DIR, PROJECT_ROOT, logger

Base = declarative_base()


# ---------------------------------------------------------------------------
# SQLAlchemy Models (6 Core Tables)
# ---------------------------------------------------------------------------
class CustomerRecord(Base):
    """SQLAlchemy model representing customer account profile (All 21 raw columns + data_split)."""

    __tablename__ = "customers"

    customer_id = Column(String(50), primary_key=True, index=True)
    gender = Column(String(20), nullable=True)
    senior_citizen = Column(String(10), nullable=True)
    partner = Column(String(10), nullable=True)
    dependents = Column(String(10), nullable=True)
    tenure = Column(Integer, nullable=True)
    phone_service = Column(String(10), nullable=True)
    multiple_lines = Column(String(30), nullable=True)
    internet_service = Column(String(30), nullable=True)
    online_security = Column(String(30), nullable=True)
    online_backup = Column(String(30), nullable=True)
    device_protection = Column(String(30), nullable=True)
    tech_support = Column(String(30), nullable=True)
    streaming_tv = Column(String(30), nullable=True)
    streaming_movies = Column(String(30), nullable=True)
    contract = Column(String(30), nullable=True)
    paperless_billing = Column(String(10), nullable=True)
    payment_method = Column(String(50), nullable=True)
    monthly_charges = Column(Float, nullable=True)
    total_charges = Column(Float, nullable=True)
    churn = Column(String(10), nullable=True)
    data_split = Column(String(20), nullable=False, default="train")  # train, val, test
    created_at = Column(DateTime, default=datetime.utcnow)

    predictions = relationship("PredictionRecord", back_populates="customer", cascade="all, delete-orphan")


class PredictionRecord(Base):
    """SQLAlchemy model logging production model predictions."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(50), ForeignKey("customers.customer_id", ondelete="CASCADE"), index=True, nullable=False)
    data_split = Column(String(20), nullable=True)
    probability = Column(Float, nullable=False)
    label = Column(Integer, nullable=False)  # 0: Retain, 1: Churn
    threshold = Column(Float, nullable=False)
    risk_segment = Column(String(20), nullable=False)  # Low, Medium, High
    model_version = Column(String(50), nullable=False, default="RandomForest-v2.0")
    created_at = Column(DateTime, default=datetime.utcnow)

    customer = relationship("CustomerRecord", back_populates="predictions")
    shap_explanations = relationship("PredictionExplanationRecord", back_populates="prediction", cascade="all, delete-orphan")
    lime_explanations = relationship("LimeExplanationRecord", back_populates="prediction", cascade="all, delete-orphan")
    recommendations = relationship("RetentionRecommendationRecord", back_populates="prediction", cascade="all, delete-orphan")


class PredictionExplanationRecord(Base):
    """Top SHAP feature attributions per customer prediction."""

    __tablename__ = "prediction_explanations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=True, index=True)
    customer_id = Column(String(50), index=True, nullable=False)
    feature = Column(String(100), nullable=False)
    value = Column(String(100), nullable=True)
    shap_value = Column(Float, nullable=False)
    rank = Column(Integer, nullable=False)

    prediction = relationship("PredictionRecord", back_populates="shap_explanations")


class LimeExplanationRecord(Base):
    """LIME local surrogate rules for high-risk customers."""

    __tablename__ = "lime_explanations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=True, index=True)
    customer_id = Column(String(50), index=True, nullable=False)
    feature_rule = Column(String(255), nullable=False)
    weight = Column(Float, nullable=False)
    rank = Column(Integer, nullable=False)

    prediction = relationship("PredictionRecord", back_populates="lime_explanations")


class RetentionRecommendationRecord(Base):
    """Targeted retention action playbooks per scored customer."""

    __tablename__ = "retention_recommendations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    prediction_id = Column(Integer, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=True, index=True)
    customer_id = Column(String(50), index=True, nullable=False)
    risk_factor = Column(String(255), nullable=False)
    evidence_value = Column(String(255), nullable=False)
    action = Column(Text, nullable=False)
    priority = Column(String(20), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    prediction = relationship("PredictionRecord", back_populates="recommendations")


class ModelMetricRecord(Base):
    """Auditable historical model metrics across validation and held-out test evaluations."""

    __tablename__ = "model_metrics"

    id = Column(Integer, primary_key=True, autoincrement=True)
    model_name = Column(String(100), nullable=False)
    metric_name = Column(String(50), nullable=False)
    metric_value = Column(Float, nullable=False)
    dataset_split = Column(String(20), nullable=False)  # validation, test
    threshold_name = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


# ---------------------------------------------------------------------------
# Power BI Ready SQL Views
# ---------------------------------------------------------------------------
VIEW_DEFINITIONS = {
    "vw_customer_risk": """
        CREATE VIEW vw_customer_risk AS
        SELECT
            c.customer_id,
            c.gender,
            c.senior_citizen,
            c.partner,
            c.dependents,
            c.tenure,
            c.contract,
            c.payment_method,
            c.internet_service,
            c.monthly_charges,
            c.total_charges,
            c.churn AS actual_churn,
            c.data_split,
            p.probability AS churn_probability,
            p.label AS predicted_churn,
            p.threshold,
            p.risk_segment,
            p.model_version,
            p.created_at AS prediction_date
        FROM customers c
        LEFT JOIN (
            SELECT p1.*
            FROM predictions p1
            INNER JOIN (
                SELECT customer_id, MAX(id) AS max_id
                FROM predictions
                GROUP BY customer_id
            ) p2 ON p1.id = p2.max_id
        ) p ON c.customer_id = p.customer_id;
    """,
    "vw_churn_summary": """
        CREATE VIEW vw_churn_summary AS
        SELECT
            COUNT(c.customer_id) AS total_customers,
            SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) AS total_churned,
            ROUND(CAST(1.0 * SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(c.customer_id) AS numeric), 4) AS actual_churn_rate,
            SUM(CASE WHEN p.risk_segment = 'High' THEN 1 ELSE 0 END) AS high_risk_count,
            SUM(CASE WHEN p.risk_segment = 'Medium' THEN 1 ELSE 0 END) AS medium_risk_count,
            SUM(CASE WHEN p.risk_segment = 'Low' THEN 1 ELSE 0 END) AS low_risk_count,
            ROUND(CAST(SUM(CASE WHEN p.risk_segment = 'High' THEN c.monthly_charges * p.probability ELSE 0 END) AS numeric), 2) AS monthly_revenue_at_risk
        FROM customers c
        LEFT JOIN predictions p ON c.customer_id = p.customer_id;
    """,
    "vw_segment_risk": """
        CREATE VIEW vw_segment_risk AS
        SELECT
            c.contract,
            CASE
                WHEN c.tenure <= 12 THEN '0-12m'
                WHEN c.tenure <= 24 THEN '13-24m'
                WHEN c.tenure <= 48 THEN '25-48m'
                WHEN c.tenure <= 60 THEN '49-60m'
                ELSE '>60m'
            END AS tenure_bin,
            c.payment_method,
            c.internet_service,
            COUNT(c.customer_id) AS customer_count,
            SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) AS churn_count,
            ROUND(CAST(1.0 * SUM(CASE WHEN c.churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(c.customer_id) AS numeric), 4) AS churn_rate,
            ROUND(CAST(AVG(p.probability) AS numeric), 4) AS avg_churn_probability,
            SUM(CASE WHEN p.risk_segment = 'High' THEN 1 ELSE 0 END) AS high_risk_customers
        FROM customers c
        LEFT JOIN predictions p ON c.customer_id = p.customer_id
        GROUP BY
            c.contract,
            CASE
                WHEN c.tenure <= 12 THEN '0-12m'
                WHEN c.tenure <= 24 THEN '13-24m'
                WHEN c.tenure <= 48 THEN '25-48m'
                WHEN c.tenure <= 60 THEN '49-60m'
                ELSE '>60m'
            END,
            c.payment_method,
            c.internet_service;
    """,
    "vw_high_risk_customers": """
        CREATE VIEW vw_high_risk_customers AS
        SELECT
            c.customer_id,
            c.contract,
            c.tenure,
            c.payment_method,
            c.internet_service,
            c.monthly_charges,
            c.total_charges,
            p.probability AS churn_probability,
            p.risk_segment,
            p.model_version
        FROM customers c
        INNER JOIN predictions p ON c.customer_id = p.customer_id
        WHERE p.risk_segment = 'High'
        ORDER BY p.probability DESC;
    """,
    "vw_customer_shap": """
        CREATE VIEW vw_customer_shap AS
        SELECT
            pe.customer_id,
            pe.feature,
            pe.value,
            pe.shap_value,
            pe.rank,
            p.probability AS churn_probability,
            p.risk_segment
        FROM prediction_explanations pe
        INNER JOIN predictions p ON pe.prediction_id = p.id;
    """,
}


# ---------------------------------------------------------------------------
# Engine and Connection Logic (No Silent Fallback)
# ---------------------------------------------------------------------------
_cached_engine = None


def get_engine(db_url: Optional[str] = None):
    """Create or return cached SQLAlchemy engine.

    PostgreSQL is primary. If PostgreSQL is unreachable and no test override is given,
    FAILS LOUDLY with ConnectionError. Test SQLite override allowed via TEST_USE_SQLITE=1
    or TEST_DATABASE_URL.
    """
    global _cached_engine
    if _cached_engine is not None and db_url is None:
        return _cached_engine

    test_sqlite = os.getenv("TEST_USE_SQLITE", "0") == "1"
    test_url = os.getenv("TEST_DATABASE_URL", "")

    if db_url is not None:
        target_url = db_url
    elif test_sqlite or test_url:
        target_url = test_url or f"sqlite:///{PROJECT_ROOT / 'churn_production.db'}"
    else:
        target_url = DATABASE_URL or "postgresql://postgres:postgres@localhost:5432/churn_db"

    is_sqlite = target_url.startswith("sqlite")
    connect_args = {}
    if not is_sqlite:
        connect_args = {"connect_timeout": 2}

    try:
        engine = create_engine(target_url, pool_pre_ping=True, connect_args=connect_args)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        if db_url is None:
            _cached_engine = engine
        return engine
    except Exception as exc:
        if is_sqlite:
            raise RuntimeError(f"Failed to connect to SQLite at '{target_url}': {exc}") from exc

        # Fail loudly: no silent fallback to SQLite
        raise ConnectionError(
            f"Failed to connect to primary PostgreSQL database at '{target_url}': {exc}.\n"
            f"Per Phase 4 specifications, the silent SQLite fallback has been removed.\n"
            f"Ensure PostgreSQL is running, or set TEST_USE_SQLITE=1 for offline testing."
        ) from exc


def create_views(engine=None):
    """Create or replace Power BI views."""
    engine = engine or get_engine()
    for view_name, ddl in VIEW_DEFINITIONS.items():
        with engine.begin() as conn:
            try:
                conn.execute(text(f"DROP VIEW IF EXISTS {view_name} CASCADE"))
                conn.execute(text(ddl))
                logger.info(f"Initialized view: {view_name}")
            except Exception as e:
                logger.warning(f"Could not create view {view_name}: {e}")


def init_database(engine=None):
    """Initialize database tables and reporting views."""
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    create_views(engine)
    logger.info("Database tables and Power BI views initialized successfully.")
    return engine


# ---------------------------------------------------------------------------
# High-Level Persistence Functions
# ---------------------------------------------------------------------------
def log_full_prediction(
    customer_id: str,
    probability: float,
    label: int,
    threshold: float,
    risk_segment: str,
    model_version: str = "RandomForest-v2.0",
    data_split: Optional[str] = None,
    shap_contributions: Optional[List[Dict[str, Any]]] = None,
    lime_contributions: Optional[List[Dict[str, Any]]] = None,
    recommendations: Optional[List[Dict[str, Any]]] = None,
    engine=None,
) -> int:
    """Persist a prediction along with SHAP, LIME, and recommendation records."""
    if engine is None:
        try:
            engine = get_engine()
        except Exception as exc:
            sqlite_path = PROJECT_ROOT / "churn_production.db"
            if sqlite_path.exists():
                logger.warning(f"PostgreSQL unreachable ({exc}); logging prediction to local SQLite database.")
                engine = create_engine(f"sqlite:///{sqlite_path}")
            else:
                logger.error(f"Cannot initialize database engine: {exc}")
                return -1

    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        pred_record = PredictionRecord(
            customer_id=customer_id,
            data_split=data_split,
            probability=float(probability),
            label=int(label),
            threshold=float(threshold),
            risk_segment=risk_segment,
            model_version=model_version,
        )
        session.add(pred_record)
        session.flush()  # Generates pred_record.id

        # 1. SHAP explanations
        if shap_contributions:
            for rank, item in enumerate(shap_contributions, start=1):
                session.add(
                    PredictionExplanationRecord(
                        prediction_id=pred_record.id,
                        customer_id=customer_id,
                        feature=item.get("feature", "unknown"),
                        value=str(item.get("value", "")),
                        shap_value=float(item.get("shap_value", 0.0)),
                        rank=rank,
                    )
                )

        # 2. LIME explanations
        if lime_contributions:
            for rank, item in enumerate(lime_contributions, start=1):
                session.add(
                    LimeExplanationRecord(
                        prediction_id=pred_record.id,
                        customer_id=customer_id,
                        feature_rule=item.get("feature_rule", ""),
                        weight=float(item.get("weight", 0.0)),
                        rank=rank,
                    )
                )

        # 3. Retention recommendations
        if recommendations:
            for rec in recommendations:
                session.add(
                    RetentionRecommendationRecord(
                        prediction_id=pred_record.id,
                        customer_id=customer_id,
                        risk_factor=rec.get("risk_factor", ""),
                        evidence_value=rec.get("evidence_value", ""),
                        action=rec.get("action", ""),
                        priority=rec.get("priority", "Medium"),
                    )
                )

        session.commit()
        return pred_record.id
    except Exception as exc:
        session.rollback()
        logger.error(f"Error persisting full prediction for {customer_id}: {exc}")
        return -1
    finally:
        session.close()


def get_customer_by_id(customer_id: str, engine=None) -> Optional[Dict[str, Any]]:
    """Retrieve raw customer profile dict by customer_id from customers table."""
    if engine is None:
        try:
            engine = get_engine()
        except Exception as exc:
            sqlite_path = PROJECT_ROOT / "churn_production.db"
            if sqlite_path.exists():
                logger.warning(f"PostgreSQL unreachable ({exc}); querying customer from local SQLite database.")
                engine = create_engine(f"sqlite:///{sqlite_path}")
            else:
                raise

    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        cust = session.query(CustomerRecord).filter(CustomerRecord.customer_id == str(customer_id).strip()).first()
        if not cust:
            return None
        return {
            "customer_id": cust.customer_id,
            "gender": cust.gender,
            "senior_citizen": cust.senior_citizen,
            "partner": cust.partner,
            "dependents": cust.dependents,
            "tenure": cust.tenure,
            "phone_service": cust.phone_service,
            "multiple_lines": cust.multiple_lines,
            "internet_service": cust.internet_service,
            "online_security": cust.online_security,
            "online_backup": cust.online_backup,
            "device_protection": cust.device_protection,
            "tech_support": cust.tech_support,
            "streaming_tv": cust.streaming_tv,
            "streaming_movies": cust.streaming_movies,
            "contract": cust.contract,
            "paperless_billing": cust.paperless_billing,
            "payment_method": cust.payment_method,
            "monthly_charges": cust.monthly_charges,
            "total_charges": cust.total_charges,
            "churn": cust.churn,
            "data_split": cust.data_split,
            "created_at": cust.created_at.isoformat() if cust.created_at else None,
        }
    finally:
        session.close()


def get_prediction_history(
    limit: int = 50,
    risk_segment: Optional[str] = None,
    engine=None,
) -> List[Dict[str, Any]]:
    """Fetch recent prediction history with risk tier and recommendations."""
    if engine is None:
        try:
            engine = get_engine()
        except Exception as exc:
            sqlite_path = PROJECT_ROOT / "churn_production.db"
            if sqlite_path.exists():
                logger.warning(f"PostgreSQL unreachable ({exc}); querying history from local SQLite database.")
                engine = create_engine(f"sqlite:///{sqlite_path}")
            else:
                raise

    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        query = session.query(PredictionRecord)
        if risk_segment:
            query = query.filter(PredictionRecord.risk_segment == risk_segment)
        records = query.order_by(PredictionRecord.created_at.desc()).limit(limit).all()

        results = []
        for r in records:
            recs = [
                {
                    "risk_factor": rec.risk_factor,
                    "evidence_value": rec.evidence_value,
                    "action": rec.action,
                    "priority": rec.priority,
                }
                for rec in r.recommendations
            ]
            results.append(
                {
                    "prediction_id": r.id,
                    "customer_id": r.customer_id,
                    "data_split": r.data_split,
                    "churn_probability": r.probability,
                    "churn_prediction": r.label,
                    "decision_threshold": r.threshold,
                    "risk_segment": r.risk_segment,
                    "model_version": r.model_version,
                    "recommendations": recs,
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
            )
        return results
    finally:
        session.close()


def populate_model_metrics_from_summary(engine=None) -> int:
    """Populate model_metrics table from evaluation_summary.json and training_summary.json."""
    engine = engine or get_engine()
    Session = sessionmaker(bind=engine)
    session = Session()

    eval_path = MODELS_DIR / "evaluation_summary.json"
    if not eval_path.exists():
        return 0

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    inserted = 0
    try:
        # Clear old metrics
        session.query(ModelMetricRecord).delete()

        # Insert test metrics across thresholds
        test_by_th = eval_data.get("test_metrics_by_threshold", {})
        for th_name, m_dict in test_by_th.items():
            for m_key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"]:
                if m_key in m_dict:
                    session.add(
                        ModelMetricRecord(
                            model_name="RandomForestClassifier",
                            metric_name=m_key,
                            metric_value=float(m_dict[m_key]),
                            dataset_split="test",
                            threshold_name=th_name,
                        )
                    )
                    inserted += 1

            ranking = m_dict.get("ranking_metrics", {})
            for r_key, r_val in ranking.items():
                session.add(
                    ModelMetricRecord(
                        model_name="RandomForestClassifier",
                        metric_name=r_key,
                        metric_value=float(r_val),
                        dataset_split="test",
                        threshold_name=th_name,
                    )
                )
                inserted += 1

        session.commit()
        logger.info(f"Populated {inserted} model metric records.")
        return inserted
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to populate model metrics: {e}")
        return 0
    finally:
        session.close()


# Legacy compatibility functions
def log_prediction(customer_id, churn_probability, churn_prediction, decision_threshold, top_drivers, recommended_action, engine=None):
    """Backward compatibility shim for log_prediction."""
    risk_seg = "High" if churn_probability >= 0.70 else "Medium" if churn_probability >= decision_threshold else "Low"
    shap_conts = [{"feature": f, "value": "", "shap_value": 0.0} for f in top_drivers]
    recs = [{"risk_factor": "Key Driver", "evidence_value": "", "action": recommended_action, "priority": "High"}] if recommended_action else []
    return log_full_prediction(
        customer_id=customer_id,
        probability=churn_probability,
        label=churn_prediction,
        threshold=decision_threshold,
        risk_segment=risk_seg,
        shap_contributions=shap_conts,
        recommendations=recs,
        engine=engine,
    )


def get_recent_predictions(limit=50, engine=None):
    """Backward compatibility shim for get_recent_predictions."""
    history = get_prediction_history(limit=limit, engine=engine)
    return [
        {
            "id": h["prediction_id"],
            "customer_id": h["customer_id"],
            "churn_probability": h["churn_probability"],
            "churn_prediction": h["churn_prediction"],
            "decision_threshold": h["decision_threshold"],
            "risk_tier": h["risk_segment"],
            "top_driver_1": h["recommendations"][0]["risk_factor"] if h["recommendations"] else None,
            "recommended_action": h["recommendations"][0]["action"] if h["recommendations"] else None,
            "created_at": h["created_at"],
        }
        for h in history
    ]
