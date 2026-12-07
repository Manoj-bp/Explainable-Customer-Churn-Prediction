#!/usr/bin/env bash
# run_all.sh
# Full end-to-end pipeline orchestration for churn-xai (Linux / macOS Bash)
# Usage: bash run_all.sh [--skip-tests] [--skip-postgres]
# Prerequisite: PostgreSQL running locally with churn_db created.
#               Set DATABASE_URL before running, or create a .env file.

set -euo pipefail

SKIP_TESTS=0
SKIP_POSTGRES=0
START_TIME=$(date +%s)
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

for arg in "$@"; do
    case $arg in
        --skip-tests)    SKIP_TESTS=1 ;;
        --skip-postgres) SKIP_POSTGRES=1 ;;
    esac
done

step() { echo; echo "======================================================================"; echo "  $1"; echo "======================================================================"; }
fail() { echo "ERROR: $1" >&2; exit 1; }

# ---------------------------------------------------------------------------
# 0. Load .env if present
# ---------------------------------------------------------------------------
if [ -f "$PROJECT_ROOT/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env"
    set +a
    echo "Loaded environment from .env"
fi

cd "$PROJECT_ROOT/backend"

if [ "$SKIP_POSTGRES" -eq 0 ] && [ -z "${DATABASE_URL:-}" ]; then
    fail "DATABASE_URL is not set. Set it in .env or export it before running."
fi

# ---------------------------------------------------------------------------
# Step 1 — Preprocessing
# ---------------------------------------------------------------------------
step "Step 1/7 — Preprocessing & Stratified Data Split"
python -m src.preprocessing

# ---------------------------------------------------------------------------
# Step 2 — Training
# ---------------------------------------------------------------------------
step "Step 2/7 — 5-Fold CV + Optuna Hyperparameter Tuning"
python -m src.train

# ---------------------------------------------------------------------------
# Step 3 — Evaluation
# ---------------------------------------------------------------------------
step "Step 3/7 — Held-Out Test Evaluation & Threshold Selection"
python -m src.evaluate

# ---------------------------------------------------------------------------
# Step 4 — Explainability
# ---------------------------------------------------------------------------
step "Step 4/7 — SHAP Global/Local + LIME Comparison"
python -m src.explain

# ---------------------------------------------------------------------------
# Step 5 — Tests
# ---------------------------------------------------------------------------
if [ "$SKIP_TESTS" -eq 0 ]; then
    step "Step 5/7 — Pytest Suite (43 tests, SQLite mode)"
    TEST_USE_SQLITE=1 python -m pytest tests/ -v --tb=short -q
else
    echo "  [Skipped] Tests skipped via --skip-tests flag."
fi

# ---------------------------------------------------------------------------
# Step 6 — Batch Score → PostgreSQL
# ---------------------------------------------------------------------------
if [ "$SKIP_POSTGRES" -eq 0 ]; then
    step "Step 6/7 — Batch Score 7,043 Customers → PostgreSQL"
    python scripts/score_all_customers.py
else
    echo "  [Skipped] PostgreSQL batch scoring skipped via --skip-postgres flag."
fi

# ---------------------------------------------------------------------------
# Step 7 — Export CSVs
# ---------------------------------------------------------------------------
step "Step 7/7 — Export 5 Power BI Views to exports/ CSV"
if [ "$SKIP_POSTGRES" -eq 0 ]; then
    python scripts/export_views_to_csv.py
else
    TEST_USE_SQLITE=1 python scripts/export_views_to_csv.py
fi

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
END_TIME=$(date +%s)
ELAPSED=$(( (END_TIME - START_TIME) / 60 ))
echo
echo "======================================================================"
echo "  Pipeline complete in ${ELAPSED} minutes."
echo "  Next steps:"
echo "    uvicorn api.main:app --host 127.0.0.1 --port 8000   # FastAPI"
echo "    streamlit run ../frontend/streamlit_app.py            # Dashboard"
echo "======================================================================"

