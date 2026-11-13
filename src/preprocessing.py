"""Data preprocessing and transformation pipeline for Telco Customer Churn.

Handles:
- Cleaning: TotalCharges blank strings → NaN; customerID removed from features.
- Feature engineering via TelcoFeatureEngineer (stateless; safe in CV).
- ColumnTransformer: impute + scale (numerical); impute + one-hot (categorical).
  OneHotEncoder uses drop='if_binary' and handle_unknown='error' so unknown
  category values raise ValueError instead of silently becoming zeros.
- Stratified 70% / 15% / 15% Train / Val / Test splitting.
- Schema generation: saves training category lists to models/schema.json so
  the API Pydantic models and Streamlit selectboxes use exactly those values.

Anti-leakage guarantee:
  All fit-time statistics (imputer medians/modes, scaler means/stds, OHE categories)
  are derived from the TRAINING PARTITION ONLY. The ColumnTransformer is embedded
  inside the full sklearn Pipeline together with the model, so cross-validation
  cannot leak test-fold statistics into training.

Change log (Phase 0):
- Removed monthly_charge_ratio and has_partner_dependents from feature lists.
- Changed OHE handle_unknown from 'ignore' to 'error' — unknown values now raise
  ValueError with a clear message rather than silently becoming all zeros.
- Added generate_schema_json() to persist allowed category values after fit.
- TelcoPreprocessor.fit() now calls generate_schema_json() automatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_CATEGORICAL_COLS,
    ALL_NUMERICAL_COLS,
    DATA_PROCESSED_DIR,
    ID_COLUMN,
    MODELS_DIR,
    RANDOM_STATE,
    SCHEMA_FILE,
    TARGET_COLUMN,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    logger,
)
from src.data_loader import load_raw_data
from src.features import TelcoFeatureEngineer


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Perform baseline structural cleaning on raw Telco DataFrame.

    - Converts TotalCharges blank strings/whitespace to numeric.
    - Zero-tenure fix: for tenure == 0, TotalCharges is set to 0.0 (not median-imputed).
    - Standardizes SeniorCitizen to string so OHE treats it as categorical.
    - Drops ID column from feature set.
    """
    df_clean = df.copy()

    # Convert TotalCharges blank strings/whitespace to numeric
    if "TotalCharges" in df_clean.columns:
        df_clean["TotalCharges"] = pd.to_numeric(
            df_clean["TotalCharges"].astype(str).str.strip(), errors="coerce"
        )
        tenure_col = "tenure" if "tenure" in df_clean.columns else ("Tenure" if "Tenure" in df_clean.columns else None)
        if tenure_col:
            tenure_vals = pd.to_numeric(df_clean[tenure_col], errors="coerce").fillna(0)
            df_clean.loc[tenure_vals == 0, "TotalCharges"] = 0.0

    # Standardize SeniorCitizen to string category
    if "SeniorCitizen" in df_clean.columns:
        df_clean["SeniorCitizen"] = df_clean["SeniorCitizen"].astype(str)

    # Drop ID column if present in feature set
    if ID_COLUMN in df_clean.columns:
        df_clean = df_clean.drop(columns=[ID_COLUMN])

    return df_clean


def build_preprocessor_pipeline(
    numerical_cols: list[str] = ALL_NUMERICAL_COLS,
    categorical_cols: list[str] = ALL_CATEGORICAL_COLS,
) -> ColumnTransformer:
    """Construct Scikit-Learn ColumnTransformer pipeline.

    Numerical Pipeline:
      - SimpleImputer(strategy='median')
      - StandardScaler()

    Categorical Pipeline:
      - SimpleImputer(strategy='most_frequent')
      - OneHotEncoder(drop='if_binary', handle_unknown='error', sparse_output=False)
        'error' means unknown category values raise ValueError — no silent zeros.
    """
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="error",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_cols),
            ("cat", cat_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def generate_schema_json(preprocessor: ColumnTransformer, schema_path: Path = SCHEMA_FILE) -> dict:
    """Persist allowed category values seen during training to models/schema.json.

    This file is the single source of truth for:
      - Pydantic Literal/Enum fields in api/main.py
      - Streamlit selectbox options in app/streamlit_app.py
    Unknown values submitted to the API return HTTP 422 (Unprocessable Entity).

    Returns:
        Dict mapping column name → sorted list of allowed string values.
    """
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_cols = preprocessor.transformers_[1][2]  # list of column names

    schema: dict = {}
    for col, categories in zip(cat_cols, cat_encoder.categories_):
        schema[col] = sorted([str(c) for c in categories])

    schema_path.parent.mkdir(parents=True, exist_ok=True)
    with open(schema_path, "w") as f:
        json.dump(schema, f, indent=2)
    logger.info(f"Schema written to {schema_path}")
    return schema


def create_stratified_splits(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split raw data into stratified Train, Validation, and Test partitions.

    Ratios: 70% Train, 15% Validation, 15% Test.
    Stratified on target Churn column.
    Returns DataFrames with a 'data_split' column added.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Train, val, and test ratios must sum to 1.0")

    # First split: Separate Train (70%) from combined Val + Test (30%)
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df[TARGET_COLUMN],
        random_state=random_state,
    )

    # Second split: Divide remaining 30% equally into Val (15%) and Test (15%)
    val_share = val_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_share),
        stratify=temp_df[TARGET_COLUMN],
        random_state=random_state,
    )

    # Tag each partition
    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    train_df["data_split"] = "train"
    val_df["data_split"] = "val"
    test_df["data_split"] = "test"

    logger.info(
        f"Stratified Splits: Train={len(train_df)} ({len(train_df)/len(df):.1%}), "
        f"Val={len(val_df)} ({len(val_df)/len(df):.1%}), "
        f"Test={len(test_df)} ({len(test_df)/len(df):.1%})"
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


class TelcoPreprocessor:
    """End-to-end preprocessing wrapper managing feature engineering and transformation.

    Note: For cross-validation use, prefer building a full sklearn Pipeline that
    includes TelcoFeatureEngineer → ColumnTransformer → model, so the ColumnTransformer
    is re-fitted on each train fold. TelcoPreprocessor is used for the FINAL model
    fit on the full training partition and for inference.
    """

    def __init__(self):
        self.feature_engineer = TelcoFeatureEngineer()
        self.preprocessor = build_preprocessor_pipeline()
        self.feature_names_: list[str] = []
        self.is_fitted: bool = False
        self.schema_: dict = {}

    def fit(self, X: pd.DataFrame, y=None):
        """Fit preprocessor exclusively on training partition to prevent leakage."""
        X_clean = clean_raw_dataframe(X)
        X_featured = self.feature_engineer.transform(X_clean)
        self.preprocessor.fit(X_featured)

        # Extract encoded feature names
        num_cols = ALL_NUMERICAL_COLS
        cat_encoder = self.preprocessor.named_transformers_["cat"].named_steps["onehot"]
        cat_features = cat_encoder.get_feature_names_out(ALL_CATEGORICAL_COLS).tolist()
        self.feature_names_ = num_cols + cat_features
        self.is_fitted = True

        # Persist schema for API and Streamlit
        self.schema_ = generate_schema_json(self.preprocessor)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform input features using fitted statistics."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform can be called.")
        X_clean = clean_raw_dataframe(X)
        X_featured = self.feature_engineer.transform(X_clean)
        transformed_array = self.preprocessor.transform(X_featured)
        return pd.DataFrame(transformed_array, columns=self.feature_names_)

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        """Fit on X and return transformed DataFrame."""
        return self.fit(X, y).transform(X)

    def save(self, filepath: Path | str = MODELS_DIR / "preprocessor.joblib"):
        """Save fitted preprocessor components to disk."""
        filepath = Path(filepath)
        data = {
            "preprocessor": self.preprocessor,
            "feature_names": self.feature_names_,
            "is_fitted": self.is_fitted,
            "schema": self.schema_,
        }
        joblib.dump(data, filepath)
        logger.info(f"Saved fitted preprocessor to {filepath}")

    @classmethod
    def load(cls, filepath: Path | str = MODELS_DIR / "preprocessor.joblib") -> "TelcoPreprocessor":
        """Load fitted preprocessor from disk."""
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Preprocessor file not found at {filepath}")
        loaded = joblib.load(filepath)
        if isinstance(loaded, dict):
            instance = cls()
            instance.preprocessor = loaded["preprocessor"]
            instance.feature_names_ = loaded["feature_names"]
            instance.is_fitted = loaded["is_fitted"]
            instance.schema_ = loaded.get("schema", {})
            return instance
        return loaded


def prepare_and_save_data():
    """Execute complete data preparation and save splits to data/processed/."""
    raw_df = load_raw_data()
    train_df, val_df, test_df = create_stratified_splits(raw_df)

    # Columns to drop for modeling (ID, target, split marker)
    drop_cols = [TARGET_COLUMN, "data_split"]

    # Fit preprocessor on train only
    preprocessor = TelcoPreprocessor()
    X_train_raw = train_df.drop(columns=drop_cols, errors="ignore")
    y_train = (train_df[TARGET_COLUMN] == "Yes").astype(int)

    preprocessor.fit(X_train_raw)

    # Transform all three splits
    X_train = preprocessor.transform(X_train_raw)
    X_val = preprocessor.transform(val_df.drop(columns=drop_cols, errors="ignore"))
    y_val = (val_df[TARGET_COLUMN] == "Yes").astype(int)

    X_test = preprocessor.transform(test_df.drop(columns=drop_cols, errors="ignore"))
    y_test = (test_df[TARGET_COLUMN] == "Yes").astype(int)

    # Attach labels to processed DataFrames
    train_processed = X_train.copy()
    train_processed[TARGET_COLUMN] = y_train.values

    val_processed = X_val.copy()
    val_processed[TARGET_COLUMN] = y_val.values

    test_processed = X_test.copy()
    test_processed[TARGET_COLUMN] = y_test.values

    # Save to parquet
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_processed.to_parquet(DATA_PROCESSED_DIR / "train.parquet", index=False)
    val_processed.to_parquet(DATA_PROCESSED_DIR / "val.parquet", index=False)
    test_processed.to_parquet(DATA_PROCESSED_DIR / "test.parquet", index=False)

    # Save raw split copies (keep data_split column) for original feature inspection
    train_df.to_parquet(DATA_PROCESSED_DIR / "raw_train.parquet", index=False)
    val_df.to_parquet(DATA_PROCESSED_DIR / "raw_val.parquet", index=False)
    test_df.to_parquet(DATA_PROCESSED_DIR / "raw_test.parquet", index=False)

    # Save preprocessor (also writes schema.json)
    preprocessor.save(MODELS_DIR / "preprocessor.joblib")

    # Save metadata
    metadata = {
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "feature_count": len(preprocessor.feature_names_),
        "feature_names": preprocessor.feature_names_,
        "churn_rate_train": float(y_train.mean()),
        "churn_rate_val": float(y_val.mean()),
        "churn_rate_test": float(y_test.mean()),
    }
    with open(DATA_PROCESSED_DIR / "features_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Data preparation completed successfully.")
    return metadata


if __name__ == "__main__":
    meta = prepare_and_save_data()
    print("\n=== Data Preprocessing & Splitting Summary ===")
    print(f"Train samples: {meta['train_samples']} (Churn: {meta['churn_rate_train']:.2%})")
    print(f"Val samples:   {meta['val_samples']} (Churn: {meta['churn_rate_val']:.2%})")
    print(f"Test samples:  {meta['test_samples']} (Churn: {meta['churn_rate_test']:.2%})")
    print(f"Total encoded features: {meta['feature_count']}")
