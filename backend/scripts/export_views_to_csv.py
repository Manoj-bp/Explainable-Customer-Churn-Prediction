"""Export Power BI SQL views to CSV as fallback datasets.

Queries all 5 Power BI-ready views and dumps them into exports/ folder:
- exports/vw_customer_risk.csv
- exports/vw_churn_summary.csv
- exports/vw_segment_risk.csv
- exports/vw_high_risk_customers.csv
- exports/vw_customer_shap.csv
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pandas as pd
from sqlalchemy import text

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.config import logger
from src.database import get_engine, init_database

EXPORTS_DIR = PROJECT_ROOT / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

VIEWS_TO_EXPORT = [
    "vw_customer_risk",
    "vw_churn_summary",
    "vw_segment_risk",
    "vw_high_risk_customers",
    "vw_customer_shap",
]


def export_views(engine=None) -> dict[str, int]:
    """Query each Power BI SQL view and save to CSV in exports/."""
    engine = engine or get_engine()
    # Ensure database and views are initialized
    init_database(engine)

    row_counts = {}

    with engine.connect() as conn:
        for view_name in VIEWS_TO_EXPORT:
            logger.info(f"Querying view '{view_name}'...")
            query = text(f"SELECT * FROM {view_name}")
            df = pd.read_sql_query(query, conn)
            out_path = EXPORTS_DIR / f"{view_name}.csv"
            df.to_csv(out_path, index=False)
            row_counts[view_name] = len(df)
            logger.info(f"Exported {len(df)} rows from '{view_name}' to {out_path.name}")

    return row_counts


if __name__ == "__main__":
    if not os.getenv("DATABASE_URL"):
        os.environ["TEST_USE_SQLITE"] = "1"
    counts = export_views()
    print("\n=== Power BI Views CSV Export Complete ===")
    for v, c in counts.items():
        print(f"  - {v}.csv: {c:,} rows")

