"""Configuration and global constants for the Telco Churn XAI project."""

import logging
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables if present
load_dotenv()

# Project directory structure
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Ensure runtime directories exist
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Raw data file location — single source of truth (TelecomCustomerChurn_01.csv)
RAW_DATA_FILE = DATA_RAW_DIR / "TelecomCustomerChurn_01.csv"

# Fallback kept for backward-compatibility only; remove after Phase 1 completes
FALLBACK_RAW_FILE = RAW_DATA_FILE  # same file; no silent second-CSV fallback

# Global Random Seed
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))

# Dataset column definitions
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"

# Baseline numerical columns in raw dataset
NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Binary & Categorical columns (matches actual training data categories)
CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Engineered numerical columns
# REMOVED: monthly_charge_ratio (explodes for tenure=0 rows)
# REMOVED: has_partner_dependents (redundant; Partner and Dependents already one-hot encoded)
ENGINEERED_NUMERICAL_COLS = [
    "charges_per_tenure",
    "total_services_count",
    "is_automatic_payment",
    "has_streaming_bundle",
]

# Engineered categorical columns
ENGINEERED_CATEGORICAL_COLS = [
    "tenure_bin",
]

# All numerical and categorical columns after feature engineering
ALL_NUMERICAL_COLS = NUMERICAL_COLS + ENGINEERED_NUMERICAL_COLS
ALL_CATEGORICAL_COLS = CATEGORICAL_COLS + ENGINEERED_CATEGORICAL_COLS

# Train / Validation / Test split ratios (70 / 15 / 15)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cross-Validation settings
CV_FOLDS = 5

# Cost-benefit assumptions for decision threshold optimization (clearly labeled assumptions)
RETENTION_OFFER_COST = float(os.getenv("RETENTION_OFFER_COST", 50.0))  # Assumed cost of intervention ($)
CUSTOMER_LTV = float(os.getenv("CUSTOMER_LTV", 500.0))  # Assumed customer lifetime value ($)

# Schema file (categories seen in training — built at training time)
SCHEMA_FILE = MODELS_DIR / "schema.json"

# Database URL — PostgreSQL required; SQLite only via TEST_DATABASE_URL env var
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "",  # empty → will raise at connection time (fail loudly, not silently)
)
# Allow SQLite override for pytest only
TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "")

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("churn_xai")
