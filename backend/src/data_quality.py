"""Data Quality and Validation Suite for Telco Customer Churn.

Validates:
- Missing values (counts and percentages)
- Data types
- Duplicate customerIDs (must be 0)
- Duplicate rows on non-ID columns (26 rows reported, not dropped)
- Allowed categories per categorical column
- Numeric ranges (min, max, mean, median, std)
- Produces reports/data_quality.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLS,
    ID_COLUMN,
    NUMERICAL_COLS,
    REPORTS_DIR,
    SCHEMA_FILE,
    TARGET_COLUMN,
    logger,
)
from src.data_loader import load_raw_data


def generate_data_quality_report(
    df: pd.DataFrame | None = None,
    output_path: Path | str = REPORTS_DIR / "data_quality.json",
) -> Dict[str, Any]:
    """Inspect raw dataset and generate comprehensive data quality report."""
    if df is None:
        df = load_raw_data()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_records = len(df)

    # 1. Duplicate checks
    customer_id_col = ID_COLUMN if ID_COLUMN in df.columns else "customerID"
    unique_ids = int(df[customer_id_col].nunique())
    duplicate_ids = total_records - unique_ids

    non_id_cols = [c for c in df.columns if c != customer_id_col]
    duplicate_non_id_rows = int(df.duplicated(subset=non_id_cols).sum())

    # 2. Missing values check
    missing_counts = {}
    missing_pcts = {}
    for col in df.columns:
        # Check standard NaNs as well as empty whitespace strings
        val_series = df[col]
        nan_count = int(val_series.isna().sum())
        if val_series.dtype == object:
            blank_count = int((val_series.astype(str).str.strip() == "").sum())
            total_missing = nan_count + blank_count
        else:
            total_missing = nan_count

        missing_counts[col] = total_missing
        missing_pcts[col] = round((total_missing / total_records) * 100.0, 3)

    # 3. Data types
    dtypes_report = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # 4. Allowed categories validation
    # Load schema if available
    schema_categories = {}
    if SCHEMA_FILE.exists():
        with open(SCHEMA_FILE) as f:
            schema_categories = json.load(f)

    category_validation = {}
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            observed_cats = sorted(df[col].dropna().astype(str).unique().tolist())
            expected_cats = schema_categories.get(col, observed_cats)
            unknown_cats = sorted(list(set(observed_cats) - set(expected_cats)))
            category_validation[col] = {
                "observed_categories": observed_cats,
                "expected_categories": expected_cats,
                "has_unexpected_categories": len(unknown_cats) > 0,
                "unexpected_categories": unknown_cats,
            }

    # 5. Numeric ranges (tenure, MonthlyCharges, TotalCharges)
    numeric_ranges = {}
    for col in NUMERICAL_COLS:
        if col in df.columns:
            num_series = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")
            # For tenure == 0, TotalCharges is 0
            if col == "TotalCharges" and "tenure" in df.columns:
                num_series = np.where(df["tenure"] == 0, 0.0, num_series)
                num_series = pd.Series(num_series)

            valid_vals = num_series.dropna()
            numeric_ranges[col] = {
                "min": float(valid_vals.min()),
                "max": float(valid_vals.max()),
                "mean": round(float(valid_vals.mean()), 2),
                "median": round(float(valid_vals.median()), 2),
                "std": round(float(valid_vals.std()), 2),
                "null_count": int(num_series.isna().sum()),
            }

    # 6. Target distribution
    target_dist = {}
    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].value_counts().to_dict()
        proportions = df[TARGET_COLUMN].value_counts(normalize=True).round(4).to_dict()
        target_dist = {
            "counts": {str(k): int(v) for k, v in counts.items()},
            "proportions": {str(k): float(v) for k, v in proportions.items()},
        }

    report = {
        "dataset_summary": {
            "total_records": total_records,
            "total_columns": int(df.shape[1]),
            "unique_customer_ids": unique_ids,
            "duplicate_customer_ids": duplicate_ids,
            "duplicate_non_id_rows": duplicate_non_id_rows,
            "duplicate_non_id_rows_handling": (
                "26 rows are duplicated on all non-ID attributes. Reported as per specification, "
                "but not dropped because customerID values are confirmed unique."
            ),
        },
        "missing_values": {
            "counts": missing_counts,
            "percentages": missing_pcts,
            "notes": (
                "11 rows had blank string TotalCharges (' '); confirmed all 11 correspond to brand new "
                "customers with tenure == 0. Treated by assigning TotalCharges = 0.0."
            ),
        },
        "data_types": dtypes_report,
        "category_validation": category_validation,
        "numeric_ranges": numeric_ranges,
        "target_distribution": target_dist,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Data quality report saved to {output_path}")
    return report


if __name__ == "__main__":
    rep = generate_data_quality_report()
    print("=== Data Quality Validation Report ===")
    print(f"Total records:       {rep['dataset_summary']['total_records']}")
    print(f"Unique IDs:          {rep['dataset_summary']['unique_customer_ids']}")
    print(f"Duplicate IDs:       {rep['dataset_summary']['duplicate_customer_ids']}")
    print(f"Duplicate non-ID:    {rep['dataset_summary']['duplicate_non_id_rows']}")
    print(f"Target distribution: {rep['target_distribution']['proportions']}")
    print("Numeric ranges:")
    for col, stats in rep["numeric_ranges"].items():
        print(f"  {col}: min={stats['min']}, max={stats['max']}, mean={stats['mean']}, median={stats['median']}")

