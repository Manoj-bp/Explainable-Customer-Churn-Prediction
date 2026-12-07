# run_all.ps1
# Full end-to-end pipeline orchestration for churn-xai (Windows PowerShell)
# Usage: .\run_all.ps1
# Prerequisite: PostgreSQL running locally with churn_db created.
#               Set DATABASE_URL before running, or create a .env file.

param(
    [string]$DatabaseUrl = $env:DATABASE_URL,
    [switch]$SkipTests = $false,
    [switch]$SkipPostgres = $false
)

$ErrorActionPreference = "Stop"
$StartTime = Get-Date
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$BackendDir = Join-Path $ProjectRoot "backend"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "=" * 70 -ForegroundColor Cyan
    Write-Host "  $Message" -ForegroundColor Cyan
    Write-Host "=" * 70 -ForegroundColor Cyan
}

function Fail {
    param([string]$Message)
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

# ---------------------------------------------------------------------------
# 0. Load .env if present
# ---------------------------------------------------------------------------
$EnvFile = Join-Path $ProjectRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile | Where-Object { $_ -match "^\s*[^#]" -and $_ -match "=" } | ForEach-Object {
        $parts = $_ -split "=", 2
        $key   = $parts[0].Trim()
        $value = $parts[1].Trim()
        Set-Item "env:$key" $value
    }
    Write-Host "Loaded environment from .env" -ForegroundColor Green
}

if (-not $DatabaseUrl) {
    $DatabaseUrl = $env:DATABASE_URL
}

if (-not $SkipPostgres) {
    if (-not $DatabaseUrl) {
        Fail "DATABASE_URL is not set. Set it in .env or pass -DatabaseUrl."
    }
    $env:DATABASE_URL = $DatabaseUrl
    Write-Host "Using DATABASE_URL: $($env:DATABASE_URL -replace ':.*@', ':***@')" -ForegroundColor Green
}

Set-Location $BackendDir

# ---------------------------------------------------------------------------
# Step 1 - Preprocessing & Data Split
# ---------------------------------------------------------------------------
Write-Step "Step 1/7 - Preprocessing & Stratified Data Split"
python -m src.preprocessing
if ($LASTEXITCODE -ne 0) { Fail "Preprocessing failed." }

# ---------------------------------------------------------------------------
# Step 2 - Model Training & Cross-Validation Benchmark
# ---------------------------------------------------------------------------
Write-Step "Step 2/7 - 5-Fold CV + Optuna Hyperparameter Tuning"
python -m src.train
if ($LASTEXITCODE -ne 0) { Fail "Training failed." }

# ---------------------------------------------------------------------------
# Step 3 - Evaluation & Threshold Optimization
# ---------------------------------------------------------------------------
Write-Step "Step 3/7 - Held-Out Test Evaluation & Threshold Selection"
python -m src.evaluate
if ($LASTEXITCODE -ne 0) { Fail "Evaluation failed." }

# ---------------------------------------------------------------------------
# Step 4 - Explainability (SHAP + LIME)
# ---------------------------------------------------------------------------
Write-Step "Step 4/7 - SHAP Global/Local + LIME Comparison"
python -m src.explain
if ($LASTEXITCODE -ne 0) { Fail "Explain step failed." }

# ---------------------------------------------------------------------------
# Step 5 - Automated Test Suite
# ---------------------------------------------------------------------------
if (-not $SkipTests) {
    Write-Step "Step 5/7 - Pytest Suite (53 tests, SQLite mode)"
    $env:TEST_USE_SQLITE = "1"
    python -m pytest tests/ -v --tb=short -q
    if ($LASTEXITCODE -ne 0) { Fail "Tests failed. Fix failures before continuing." }
    Remove-Item env:TEST_USE_SQLITE -ErrorAction SilentlyContinue
} else {
    Write-Host "  [Skipped] Tests skipped via -SkipTests flag." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Step 6 - Batch Score All Customers -> PostgreSQL
# ---------------------------------------------------------------------------
if (-not $SkipPostgres) {
    Write-Step "Step 6/7 - Batch Score 7,043 Customers -> PostgreSQL"
    python scripts/score_all_customers.py
    if ($LASTEXITCODE -ne 0) { Fail "Batch scoring failed." }
} else {
    Write-Host "  [Skipped] PostgreSQL batch scoring skipped via -SkipPostgres flag." -ForegroundColor Yellow
}

# ---------------------------------------------------------------------------
# Step 7 - Export Power BI Views to CSV
# ---------------------------------------------------------------------------
Write-Step "Step 7/7 - Export 5 Power BI Views to exports/ CSV"
if (-not $SkipPostgres) {
    python scripts/export_views_to_csv.py
} else {
    $env:TEST_USE_SQLITE = "1"
    python scripts/export_views_to_csv.py
    Remove-Item env:TEST_USE_SQLITE -ErrorAction SilentlyContinue
}
if ($LASTEXITCODE -ne 0) { Fail "CSV export failed." }

# ---------------------------------------------------------------------------
# Done
# ---------------------------------------------------------------------------
$Elapsed = (Get-Date) - $StartTime
Write-Host ""
Write-Host "=" * 70 -ForegroundColor Green
Write-Host "  Pipeline complete in $([math]::Round($Elapsed.TotalMinutes, 1)) minutes." -ForegroundColor Green
Write-Host "  Next steps:" -ForegroundColor Green
Write-Host "    uvicorn api.main:app --host 127.0.0.1 --port 8000   # FastAPI" -ForegroundColor Green
Write-Host "    streamlit run ..\frontend\streamlit_app.py             # Dashboard" -ForegroundColor Green
Write-Host "=" * 70 -ForegroundColor Green

