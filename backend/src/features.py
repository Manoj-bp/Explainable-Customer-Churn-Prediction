"""Domain-specific feature engineering transformers for Telco churn prediction.

Custom scikit-learn compatible transformer implementing:
- Automatic structural cleaning (drop IDs/labels, clean numeric strings)
- Tenure binning (0-12m, 13-24m, 25-48m, 49-60m, >60m)
- charges_per_tenure: safe ratio (TotalCharges/tenure when tenure>0, else MonthlyCharges)
- Total active services count
- Automatic payment indicator
- Streaming bundle indicator

REMOVED features (Phase 0 bug fixes):
- monthly_charge_ratio: exploded to ~200k-800k for the 11 zero-tenure customers.
- has_partner_dependents: binary OR of Partner==Yes and Dependents==Yes (redundant).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import logger


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Transformer for engineering domain features from raw Telco customer records.

    All computations are stateless (no fit-time statistics derived from data),
    so this transformer is safe to embed directly into an sklearn Pipeline
    without risk of cross-validation leakage.
    """

    def __init__(self):
        self.feature_names_out_: list[str] = []

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless — fit is a no-op."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features on input DataFrame without mutating original.

        Args:
            X: Input DataFrame containing Telco customer attributes.

        Returns:
            DataFrame augmented with engineered features and cleaned types.
        """
        df = X.copy()

        # Drop non-feature columns if present
        drop_cols = ["customerID", "customerid", "Churn", "churn", "data_split"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # Normalize column name casing if needed
        if "Tenure" in df.columns and "tenure" not in df.columns:
            df["tenure"] = df["Tenure"]
        if "Gender" in df.columns and "gender" not in df.columns:
            df["gender"] = df["Gender"]

        # Ensure tenure is numeric
        tenure = pd.to_numeric(df.get("tenure", 0), errors="coerce").fillna(0)
        df["tenure"] = tenure

        # 1. Tenure Bins (categorical)
        bins = [-1, 12, 24, 48, 60, 100]
        labels = ["0-12m", "13-24m", "25-48m", "49-60m", ">60m"]
        df["tenure_bin"] = pd.cut(tenure, bins=bins, labels=labels).astype(str)

        # Ensure TotalCharges and MonthlyCharges are numeric; for tenure==0 -> TotalCharges=0.0
        if "TotalCharges" in df.columns:
            total_charges_raw = pd.to_numeric(
                df["TotalCharges"].astype(str).str.strip(), errors="coerce"
            )
            total_charges = np.where(tenure == 0, 0.0, total_charges_raw)
            total_charges = pd.Series(total_charges, index=df.index).fillna(0.0)
            df["TotalCharges"] = total_charges
        else:
            total_charges = pd.Series(0.0, index=df.index)
            df["TotalCharges"] = total_charges

        monthly_charges = pd.to_numeric(
            df.get("MonthlyCharges", 0.0), errors="coerce"
        ).fillna(0.0)
        df["MonthlyCharges"] = monthly_charges

        # 2. charges_per_tenure — SAFE zero-tenure formula:
        #    When tenure > 0: TotalCharges / tenure
        #    When tenure == 0: MonthlyCharges
        charges_per_tenure = np.where(
            tenure > 0,
            total_charges / tenure,
            monthly_charges,
        )
        df["charges_per_tenure"] = pd.Series(charges_per_tenure, index=df.index)

        # 3. Total services count (stickiness metric)
        service_cols_yes = [
            "PhoneService",
            "MultipleLines",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
        services_count = pd.Series(0, index=df.index)
        for col in service_cols_yes:
            if col in df.columns:
                services_count += (df[col].astype(str).str.strip() == "Yes").astype(int)

        if "InternetService" in df.columns:
            services_count += (
                df["InternetService"].astype(str).str.strip().isin(["DSL", "Fiber optic"])
            ).astype(int)

        df["total_services_count"] = services_count

        # 4. Automatic payment method indicator
        pm = df.get("PaymentMethod", "").astype(str).str.lower()
        df["is_automatic_payment"] = pm.str.contains("automatic").astype(int)

        # 5. Streaming bundle indicator (both TV and Movies)
        tv_yes = (df.get("StreamingTV", "No").astype(str).str.strip() == "Yes")
        movies_yes = (df.get("StreamingMovies", "No").astype(str).str.strip() == "Yes")
        df["has_streaming_bundle"] = (tv_yes & movies_yes).astype(int)

        # Standardize SeniorCitizen to string category
        if "SeniorCitizen" in df.columns:
            df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)

        self.feature_names_out_ = df.columns.tolist()
        return df

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convenience function to apply TelcoFeatureEngineer to a DataFrame."""
    transformer = TelcoFeatureEngineer()
    return transformer.transform(df)


if __name__ == "__main__":
    from src.data_loader import load_raw_data

    raw = load_raw_data()
    featured = engineer_features(raw)
    print("Engineered features sample:")
    print(
        featured[
            [
                "tenure",
                "tenure_bin",
                "charges_per_tenure",
                "total_services_count",
                "is_automatic_payment",
                "has_streaming_bundle",
            ]
        ].head()
    )
    # Verify zero-tenure rows have safe charges_per_tenure
    zero_tenure = featured[featured["tenure"] == 0]
    print(f"\nZero-tenure rows ({len(zero_tenure)} total):")
    print(zero_tenure[["tenure", "MonthlyCharges", "charges_per_tenure"]].to_string())
