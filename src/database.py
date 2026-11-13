"""SQLAlchemy Database models and persistence layer.

Supports PostgreSQL with transparent SQLite fallback for resilient local development.
Stores processed customer records and logged inference predictions with audit timestamps.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
import os

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import DATABASE_URL, PROJECT_ROOT, logger

Base = declarative_base()


class CustomerRecord(Base):
    """SQLAlchemy model representing customer account profile."""

    __tablename__ = "customers"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(50), unique=True, index=True, nullable=False)
    gender = Column(String(20))
    senior_citizen = Column(String(10))
    partner = Column(String(10))
    dependents = Column(String(10))
    tenure = Column(Integer)
    phone_service = Column(String(10))
    multiple_lines = Column(String(30))
    internet_service = Column(String(30))
    contract = Column(String(30))
    payment_method = Column(String(50))
    monthly_charges = Column(Float)
    total_charges = Column(Float, nullable=True)
    churn = Column(String(10), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class PredictionRecord(Base):
    """SQLAlchemy model logging production model predictions and SHAP explanations."""

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    customer_id = Column(String(50), index=True, nullable=False)
    churn_probability = Column(Float, nullable=False)
    churn_prediction = Column(Integer, nullable=False)  # 0: Retain, 1: Churn
    decision_threshold = Column(Float, nullable=False)
    top_driver_1 = Column(String(100), nullable=True)
    top_driver_2 = Column(String(100), nullable=True)
    top_driver_3 = Column(String(100), nullable=True)
    recommended_action = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


_cached_engine = None


def get_engine(db_url: Optional[str] = None):
    """Create or return cached SQLAlchemy engine, falling back to SQLite fast if PostgreSQL is unavailable."""
    global _cached_engine
    if _cached_engine is not None and db_url is None:
        return _cached_engine

    target_url = db_url or DATABASE_URL
    connect_args = {}
    if "postgresql" in target_url:
        connect_args = {"connect_timeout": 1}

    try:
        engine = create_engine(target_url, pool_pre_ping=True, connect_args=connect_args)
        with engine.connect() as conn:
            pass
        if db_url is None:
            _cached_engine = engine
        return engine
    except Exception as exc:
        fallback_url = f"sqlite:///{PROJECT_ROOT / 'churn_production.db'}"
        logger.warning(
            f"Could not connect to database at {target_url} ({exc}). "
            f"Falling back to local SQLite engine at: {fallback_url}"
        )
        engine = create_engine(fallback_url)
        if db_url is None:
            _cached_engine = engine
        return engine


def init_database(engine=None):
    """Initialize database tables according to SQLAlchemy schema."""
    engine = engine or get_engine()
    Base.metadata.create_all(engine)
    logger.info("Database schema initialized successfully.")
    return engine


def log_prediction(
    customer_id: str,
    churn_probability: float,
    churn_prediction: int,
    decision_threshold: float,
    top_drivers: List[str],
    recommended_action: str,
    engine=None,
) -> int:
    """Persist a single prediction log into the database."""
    engine = engine or get_engine()
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        record = PredictionRecord(
            customer_id=customer_id,
            churn_probability=float(churn_probability),
            churn_prediction=int(churn_prediction),
            decision_threshold=float(decision_threshold),
            top_driver_1=top_drivers[0] if len(top_drivers) > 0 else None,
            top_driver_2=top_drivers[1] if len(top_drivers) > 1 else None,
            top_driver_3=top_drivers[2] if len(top_drivers) > 2 else None,
            recommended_action=recommended_action,
        )
        session.add(record)
        session.commit()
        record_id = record.id
        return record_id
    except Exception as exc:
        session.rollback()
        logger.error(f"Failed to log prediction to database: {exc}")
        return -1
    finally:
        session.close()


def get_recent_predictions(limit: int = 50, engine=None) -> List[Dict[str, Any]]:
    """Retrieve recent predictions from the database."""
    engine = engine or get_engine()
    Session = sessionmaker(bind=engine)
    session = Session()

    try:
        records = (
            session.query(PredictionRecord)
            .order_by(PredictionRecord.created_at.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "id": r.id,
                "customer_id": r.customer_id,
                "churn_probability": r.churn_probability,
                "churn_prediction": r.churn_prediction,
                "decision_threshold": r.decision_threshold,
                "top_driver_1": r.top_driver_1,
                "top_driver_2": r.top_driver_2,
                "top_driver_3": r.top_driver_3,
                "recommended_action": r.recommended_action,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in records
        ]
    finally:
        session.close()


if __name__ == "__main__":
    eng = init_database()
    pred_id = log_prediction(
        customer_id="TEST-0001",
        churn_probability=0.884,
        churn_prediction=1,
        decision_threshold=0.48,
        top_drivers=["Month-to-month Contract", "High Monthly Charges", "Short Tenure"],
        recommended_action="Offer 12-month contract renewal discount of 15%.",
        engine=eng,
    )
    print(f"Logged test prediction with record ID: {pred_id}")
    recent = get_recent_predictions(5, engine=eng)
    print("Recent predictions logged:", len(recent))
