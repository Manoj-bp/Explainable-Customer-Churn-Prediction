"""Data loading utilities for Telco Customer Churn dataset.

Supports CSV ingestion and column normalization.
PostgreSQL is the primary database (see src/database.py).
The silent SQLite fallback has been removed (Phase 4).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import (
    RAW_DATA_FILE,
    ID_COLUMN,
    TARGET_COLUMN,
    logger,
)

# Standard column name mapping — handles 'Tenure' (capital T) and 'Gender' (capital G)
# from the TelecomCustomerChurn_01.csv dataset as well as the original Kaggle casing.
COLUMN_NAME_MAP = {
    # gender
    "gender": "gender",
    "Gender": "gender",
    # SeniorCitizen
    "seniorcitizen": "SeniorCitizen",
    "SeniorCitizen": "SeniorCitizen",
    # Partner
    "partner": "Partner",
    "Partner": "Partner",
    # Dependents
    "dependents": "Dependents",
    "Dependents": "Dependents",
    # tenure — dataset uses 'Tenure' (capital T)
    "tenure": "tenure",
    "Tenure": "tenure",
    # PhoneService
    "phoneservice": "PhoneService",
    "PhoneService": "PhoneService",
    # MultipleLines
    "multiplelines": "MultipleLines",
    "MultipleLines": "MultipleLines",
    # InternetService
    "internetservice": "InternetService",
    "InternetService": "InternetService",
    # OnlineSecurity
    "onlinesecurity": "OnlineSecurity",
    "OnlineSecurity": "OnlineSecurity",
    # OnlineBackup
    "onlinebackup": "OnlineBackup",
    "OnlineBackup": "OnlineBackup",
    # DeviceProtection
    "deviceprotection": "DeviceProtection",
    "DeviceProtection": "DeviceProtection",
    # TechSupport
    "techsupport": "TechSupport",
    "TechSupport": "TechSupport",
    # StreamingTV
    "streamingtv": "StreamingTV",
    "StreamingTV": "StreamingTV",
    # StreamingMovies
    "streamingmovies": "StreamingMovies",
    "StreamingMovies": "StreamingMovies",
    # Contract
    "contract": "Contract",
    "Contract": "Contract",
    # PaperlessBilling
    "paperlessbilling": "PaperlessBilling",
    "PaperlessBilling": "PaperlessBilling",
    # PaymentMethod
    "paymentmethod": "PaymentMethod",
    "PaymentMethod": "PaymentMethod",
    # MonthlyCharges
    "monthlycharges": "MonthlyCharges",
    "MonthlyCharges": "MonthlyCharges",
    # TotalCharges
    "totalcharges": "TotalCharges",
    "TotalCharges": "TotalCharges",
    # Churn
    "churn": "Churn",
    "Churn": "Churn",
    # customerID
    "customerid": "customerID",
    "customerID": "customerID",
}


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame column names to standard Telco case conventions.

    Args:
        df: Input raw DataFrame.

    Returns:
        DataFrame with standardized column names.
    """
    rename_dict = {}
    for col in df.columns:
        if col in COLUMN_NAME_MAP:
            rename_dict[col] = COLUMN_NAME_MAP[col]
        elif col.lower() in COLUMN_NAME_MAP:
            rename_dict[col] = COLUMN_NAME_MAP[col.lower()]
        else:
            rename_dict[col] = col
    return df.rename(columns=rename_dict)


def load_raw_data(file_path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load the raw Telco customer churn CSV data.

    Args:
        file_path: Optional explicit file path to raw CSV.

    Returns:
        Pandas DataFrame containing raw records with normalized columns.

    Raises:
        FileNotFoundError: If the CSV is not found.
    """
    if file_path is not None:
        target_path = Path(file_path)
    elif RAW_DATA_FILE.exists():
        target_path = RAW_DATA_FILE
    else:
        raise FileNotFoundError(
            f"Could not find raw dataset at {RAW_DATA_FILE}. "
            "Ensure data/raw/TelecomCustomerChurn_01.csv exists."
        )

    logger.info(f"Loading raw dataset from {target_path}")
    df = pd.read_csv(target_path)
    df = normalize_column_names(df)

    logger.info(
        f"Loaded dataset successfully: {df.shape[0]} rows, {df.shape[1]} columns."
    )
    return df


if __name__ == "__main__":
    raw_df = load_raw_data()
    print("Dataset Summary:")
    print(f"- Rows: {raw_df.shape[0]}")
    print(f"- Columns: {raw_df.shape[1]}")
    print(f"- Target distribution:\n{raw_df[TARGET_COLUMN].value_counts(normalize=True)}")
