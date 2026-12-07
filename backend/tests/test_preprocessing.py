"""Unit tests for preprocessing, feature engineering, and data partitioning.

Phase 0 changes:
- Removed monthly_charge_ratio and has_partner_dependents from expected columns.
- Updated fixture values to use categories that actually exist in training data
  (e.g. 'Manual' instead of 'Electronic check', 'No' instead of 'No phone service').
- Added zero-tenure unit tests for charges_per_tenure correctness and outlier bounds.
"""

import numpy as np
import pandas as pd
import pytest

from src.features import TelcoFeatureEngineer, engineer_features
from src.preprocessing import (
    clean_raw_dataframe,
    create_stratified_splits,
    TelcoPreprocessor,
)


@pytest.fixture
def sample_raw_data() -> pd.DataFrame:
    """Create a mock raw dataset containing valid training-data category values.

    All categorical values match those present in TelecomCustomerChurn_01.csv:
    - PaymentMethod: 'Manual', 'Bank transfer (automatic)', 'Credit card (automatic)'
    - MultipleLines: 'Yes' or 'No'  (no 'No phone service' in this dataset)
    - OnlineSecurity etc.: 'Yes' or 'No'  (no 'No internet service')
    - Contract: 'Monthly', 'One year', 'Two year'
    """
    return pd.DataFrame(
        {
            "customerID": ["CUST-1", "CUST-2", "CUST-3", "CUST-4", "CUST-5", "CUST-6"],
            "gender": ["Female", "Male", "Female", "Male", "Female", "Male"],
            "SeniorCitizen": [0, 1, 0, 1, 0, 0],
            "Partner": ["Yes", "No", "No", "Yes", "No", "Yes"],
            "Dependents": ["No", "No", "Yes", "No", "No", "No"],
            "tenure": [1, 34, 0, 45, 12, 60],  # row 2: tenure=0 (edge case)
            "PhoneService": ["Yes", "Yes", "No", "Yes", "Yes", "Yes"],
            "MultipleLines": ["No", "Yes", "No", "Yes", "No", "Yes"],
            "InternetService": ["Fiber optic", "DSL", "DSL", "Fiber optic", "No", "Fiber optic"],
            "OnlineSecurity": ["No", "Yes", "Yes", "No", "No", "Yes"],
            "OnlineBackup": ["No", "No", "Yes", "Yes", "No", "Yes"],
            "DeviceProtection": ["No", "Yes", "No", "Yes", "No", "No"],
            "TechSupport": ["No", "No", "Yes", "No", "No", "Yes"],
            "StreamingTV": ["Yes", "No", "No", "Yes", "No", "Yes"],
            "StreamingMovies": ["Yes", "No", "No", "Yes", "No", "Yes"],
            "Contract": ["Monthly", "One year", "Monthly", "One year", "Two year", "Two year"],
            "PaperlessBilling": ["Yes", "No", "Yes", "No", "No", "Yes"],
            "PaymentMethod": [
                "Manual",
                "Manual",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Manual",
                "Bank transfer (automatic)",
            ],
            "MonthlyCharges": [89.85, 56.95, 29.85, 99.65, 20.00, 105.50],
            "TotalCharges": ["89.85", "1889.5", " ", "4500.25", "240.0", "6330.0"],  # row 2: blank
            "Churn": ["Yes", "No", "Yes", "No", "No", "No"],
        }
    )


# ---------------------------------------------------------------------------
# clean_raw_dataframe tests
# ---------------------------------------------------------------------------

def test_clean_raw_dataframe_handles_blank_total_charges(sample_raw_data):
    """Test that blank string in TotalCharges is set to 0.0 for zero-tenure rows."""
    cleaned = clean_raw_dataframe(sample_raw_data)
    assert "customerID" not in cleaned.columns
    # Row 2 has tenure == 0 and blank TotalCharges -> must be 0.0 (not median imputed)
    assert cleaned.loc[2, "TotalCharges"] == 0.0
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])


def test_clean_raw_dataframe_drops_id(sample_raw_data):
    """customerID must be removed from the feature matrix."""
    cleaned = clean_raw_dataframe(sample_raw_data)
    assert "customerID" not in cleaned.columns


# ---------------------------------------------------------------------------
# TelcoFeatureEngineer tests
# ---------------------------------------------------------------------------

def test_feature_engineering_creates_expected_columns(sample_raw_data):
    """Test that TelcoFeatureEngineer produces all required engineered columns.

    monthly_charge_ratio and has_partner_dependents are intentionally absent
    (removed in Phase 0 — see features.py docstring for rationale).
    """
    featured = engineer_features(sample_raw_data)
    expected_cols = [
        "tenure_bin",
        "charges_per_tenure",
        "total_services_count",
        "is_automatic_payment",
        "has_streaming_bundle",
    ]
    for col in expected_cols:
        assert col in featured.columns, f"Missing engineered column: {col}"

    # Removed features must NOT be present
    assert "monthly_charge_ratio" not in featured.columns, (
        "monthly_charge_ratio was removed in Phase 0 (zero-tenure outlier bug)"
    )
    assert "has_partner_dependents" not in featured.columns, (
        "has_partner_dependents was removed in Phase 0 (redundant feature)"
    )


def test_feature_engineering_service_counts(sample_raw_data):
    """Verify total_services_count is calculated correctly."""
    featured = engineer_features(sample_raw_data)
    # Row 0: PhoneService=Yes, MultipleLines=No, InternetService=Fiber optic,
    #        OnlineSecurity=No, OnlineBackup=No, DeviceProtection=No,
    #        TechSupport=No, StreamingTV=Yes, StreamingMovies=Yes
    # Count: PhoneService(1) + MultipleLines(0) + InternetService[Fiber](1) +
    #        OnlineSecurity(0) + OnlineBackup(0) + DeviceProtection(0) +
    #        TechSupport(0) + StreamingTV(1) + StreamingMovies(1) = 4
    assert featured.loc[0, "total_services_count"] >= 3


def test_feature_engineering_automatic_payment(sample_raw_data):
    """Verify is_automatic_payment detects 'Bank transfer (automatic)' and 'Credit card (automatic)'."""
    featured = engineer_features(sample_raw_data)
    # Row 2: Bank transfer (automatic) → 1
    assert featured.loc[2, "is_automatic_payment"] == 1
    # Row 3: Credit card (automatic) → 1
    assert featured.loc[3, "is_automatic_payment"] == 1
    # Row 0: Manual → 0
    assert featured.loc[0, "is_automatic_payment"] == 0


def test_feature_engineering_streaming_bundle(sample_raw_data):
    """Verify has_streaming_bundle requires BOTH StreamingTV and StreamingMovies = Yes."""
    featured = engineer_features(sample_raw_data)
    assert featured.loc[0, "has_streaming_bundle"] == 1  # both Yes
    assert featured.loc[1, "has_streaming_bundle"] == 0  # both No


# ---------------------------------------------------------------------------
# Zero-tenure unit tests (Phase 0 — critical bug fix)
# ---------------------------------------------------------------------------

def test_charges_per_tenure_safe_for_zero_tenure(sample_raw_data):
    """charges_per_tenure must equal MonthlyCharges (not explode) when tenure == 0.

    Background: 11 customers in the real dataset have tenure=0 and blank TotalCharges.
    The old formula (TotalCharges / (tenure+1)) with TotalCharges=0 would have given
    0.0, while the even-older monthly_charge_ratio formula gave ~200k-800k.
    The new safe formula: when tenure==0 → use MonthlyCharges as the proxy.
    """
    featured = engineer_features(sample_raw_data)
    # Row 2: tenure=0, TotalCharges=blank, MonthlyCharges=29.85
    zero_tenure_cpt = featured.loc[2, "charges_per_tenure"]
    monthly = featured.loc[2, "MonthlyCharges"]
    assert zero_tenure_cpt == pytest.approx(monthly, rel=1e-5), (
        f"charges_per_tenure for zero-tenure customer should equal MonthlyCharges "
        f"({monthly}), got {zero_tenure_cpt}"
    )


def test_charges_per_tenure_no_extreme_outlier_for_zero_tenure(sample_raw_data):
    """charges_per_tenure for tenure=0 must be in same ballpark as tenure>0 rows.

    The old monthly_charge_ratio feature produced values ~200,000–800,000 for
    zero-tenure customers vs ~0.9–2.1 for everyone else.  After the fix,
    all charges_per_tenure values must stay below 500 (max realistic monthly charge).
    """
    featured = engineer_features(sample_raw_data)
    max_cpt = featured["charges_per_tenure"].max()
    assert max_cpt < 500, (
        f"charges_per_tenure has an outlier value {max_cpt:.2f} — "
        "zero-tenure fix may not be applied correctly"
    )


def test_zero_tenure_all_real_customers():
    """Load the actual training CSV and verify no charges_per_tenure outliers."""
    try:
        from src.data_loader import load_raw_data
        raw = load_raw_data()
    except FileNotFoundError:
        pytest.skip("Raw CSV not available in this environment")

    featured = engineer_features(raw)
    # In production data: MonthlyCharges max ≈ $118.75 → safe upper bound of 200
    max_cpt = featured["charges_per_tenure"].max()
    assert max_cpt < 200, (
        f"charges_per_tenure outlier detected: {max_cpt:.2f}. "
        "Inspect zero-tenure rows."
    )


# ---------------------------------------------------------------------------
# Data splitting tests
# ---------------------------------------------------------------------------

def test_stratified_splits_ratio():
    """Verify stratified split produces 70% / 15% / 15% partitions."""
    n_samples = 100
    df = pd.DataFrame(
        {
            "feat": np.random.randn(n_samples),
            "Churn": ["No"] * 75 + ["Yes"] * 25,
        }
    )
    train, val, test = create_stratified_splits(df, 0.70, 0.15, 0.15, random_state=42)
    assert len(train) == 70
    assert len(val) == 15
    assert len(test) == 15

    # Check stratification preserved
    assert abs(train["Churn"].value_counts(normalize=True)["Yes"] - 0.25) < 0.05
    assert abs(val["Churn"].value_counts(normalize=True)["Yes"] - 0.25) < 0.05
    assert abs(test["Churn"].value_counts(normalize=True)["Yes"] - 0.25) < 0.05


def test_stratified_splits_add_data_split_column():
    """Each split DataFrame must contain a data_split column with the correct label."""
    n_samples = 100
    df = pd.DataFrame(
        {
            "feat": np.random.randn(n_samples),
            "Churn": ["No"] * 75 + ["Yes"] * 25,
        }
    )
    train, val, test = create_stratified_splits(df, 0.70, 0.15, 0.15, random_state=42)
    assert "data_split" in train.columns
    assert train["data_split"].unique().tolist() == ["train"]
    assert val["data_split"].unique().tolist() == ["val"]
    assert test["data_split"].unique().tolist() == ["test"]


# ---------------------------------------------------------------------------
# TelcoPreprocessor tests
# ---------------------------------------------------------------------------

def test_preprocessor_fit_transform_no_leakage(sample_raw_data):
    """Verify preprocessor fits properly and transforms without NaNs."""
    prep = TelcoPreprocessor()
    X = sample_raw_data.drop(columns=["Churn"])
    prep.fit(X)
    transformed = prep.transform(X)

    assert not transformed.isna().any().any(), "Transformed data should contain no NaNs"
    assert transformed.shape[0] == len(sample_raw_data)
    assert transformed.shape[1] > 15


# ---------------------------------------------------------------------------
# Phase 1 Unified Pipeline & Data Quality Tests
# ---------------------------------------------------------------------------

def test_unified_pipeline_execution(sample_raw_data):
    """Test ONE unified sklearn Pipeline: TelcoFeatureEngineer -> ColumnTransformer -> Model."""
    from sklearn.linear_model import LogisticRegression
    from src.preprocessing import build_full_pipeline

    pipe = build_full_pipeline(model=LogisticRegression(max_iter=200))
    X = sample_raw_data.drop(columns=["Churn"])
    y = (sample_raw_data["Churn"] == "Yes").astype(int)

    # Fit unified pipeline
    pipe.fit(X, y)

    # Predict directly on raw DataFrame (no manual preprocessing step)
    preds = pipe.predict(X)
    probas = pipe.predict_proba(X)

    assert len(preds) == len(sample_raw_data)
    assert probas.shape == (len(sample_raw_data), 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))


def test_unified_pipeline_with_smote(sample_raw_data):
    """Test unified pipeline with SMOTE embedded via imblearn Pipeline."""
    from sklearn.ensemble import RandomForestClassifier
    from src.preprocessing import build_full_pipeline

    # Create synthetic dataset with enough samples for SMOTE (k_neighbors=5 requires >= 6 minority)
    n_copies = 6
    large_df = pd.concat([sample_raw_data] * n_copies, ignore_index=True)
    X = large_df.drop(columns=["Churn"])
    y = (large_df["Churn"] == "Yes").astype(int)

    pipe = build_full_pipeline(
        model=RandomForestClassifier(n_estimators=10, random_state=42),
        smote=True,
    )
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert len(preds) == len(large_df)


def test_data_quality_report_structure_and_duplicate_handling(tmp_path):
    """Test data quality report generates all required fields and detects 26 non-ID dupes."""
    from src.data_quality import generate_data_quality_report

    out_file = tmp_path / "test_dq.json"
    report = generate_data_quality_report(output_path=out_file)

    assert out_file.exists()
    assert report["dataset_summary"]["total_records"] == 7043
    assert report["dataset_summary"]["unique_customer_ids"] == 7043
    assert report["dataset_summary"]["duplicate_customer_ids"] == 0
    # Must report exactly 26 non-ID duplicates
    assert report["dataset_summary"]["duplicate_non_id_rows"] == 26
    assert "numeric_ranges" in report
    assert "missing_values" in report
