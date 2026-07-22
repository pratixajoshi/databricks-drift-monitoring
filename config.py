"""
Central configuration for the fraud detection drift monitoring pipeline.

WHO EDITS THIS:
  Platform Engineer — fills in PLATFORM CONFIG once per model onboarding.
  Data Scientist    — fills in TEAM CONFIG for their model's thresholds.

All notebooks import from here so every table name, column name, and threshold
lives in exactly one place. To onboard a new team: copy this file, fill in
their values, and point their notebooks at the copy.
"""

# ── PLATFORM CONFIG ───────────────────────────────────────────────────────────
# Set by the platform team once when onboarding a model.
# These values must match what was used in:
#   platform/02_create_inference_table.py  (table DDL)
#   platform/01_setup_monitor.py           (monitor registration)

CATALOG        = "irs_analytics"        # Unity Catalog catalog name
SCHEMA         = "fraud_monitoring"     # schema where all tables live
TABLE_NAME     = "fraud_predictions"    # inference log table (owned by data science team)
BASELINE_TABLE = "fraud_baseline_2024"  # reference distribution for drift comparison

# Column names — must match the inference table DDL exactly
TIMESTAMP_COL  = "transaction_ts"   # TIMESTAMP column that defines daily/weekly windows
PREDICTION_COL = "fraud_score"      # model output: probability 0.0–1.0
LABEL_COL      = "is_fraud_actual"  # ground-truth label (populated T+7 days; optional)
MODEL_ID_COL   = "model_version"    # version tag — enables per-version metric slicing

# Time window sizes Lakehouse Monitoring aggregates into
GRANULARITIES  = ["1 day", "1 week"]

# ── TEAM CONFIG ───────────────────────────────────────────────────────────────
# Set by the data science team for their model's risk tolerance.
# These are the ONLY values data scientists need to change.

# DATA DRIFT: numeric features that are important enough to page on if they drift.
# Lakehouse Monitoring computes PSI + KS + Wasserstein for EVERY numeric column
# automatically — no configuration needed for that.
# List here only the columns where drift is actionable for your model.
# A breach on a low-signal column is noise; a breach on a top predictor is urgent.
CRITICAL_NUMERIC_FEATURES = [
    "V14",      # top fraud signal feature — replace with your important features
    "V17",
    "V12",
    "V10",
    "Amount",
]

# DATA DRIFT: categorical features that should trigger a chi-squared alert.
# Lakehouse Monitoring computes chi-squared + TV + JS for EVERY string column.
CRITICAL_CATEGORICAL_FEATURES = [
    "fraud_decision",   # replace with your important categorical features
]

# CONCEPT DRIFT: alert thresholds for model performance degradation.
# Set AUC_ALERT_BELOW  = (your baseline AUC) minus (your tolerated drop).
# Set RECALL_DROP_ALERT = the maximum acceptable recall drop from the prior window.
AUC_ALERT_BELOW    = 0.88   # alert if weekly AUC falls below this value
RECALL_DROP_ALERT  = 0.05   # alert if recall drops more than 5 percentage points

# PSI severity thresholds — Databricks documented values; change only if you have a reason.
PSI_MODERATE    = 0.10   # 0.10–0.20: moderate shift, watch the trend
PSI_SIGNIFICANT = 0.20   # >= 0.20: significant shift, alert fires

# ── DERIVED NAMES (computed — do not edit) ────────────────────────────────────
# Assembled from the values above so every downstream file references
# one name rather than assembling strings independently.
FULL_TABLE    = f"{CATALOG}.{SCHEMA}.{TABLE_NAME}"
DRIFT_TABLE   = f"{CATALOG}.{SCHEMA}.{TABLE_NAME}_drift_metrics"
PROFILE_TABLE = f"{CATALOG}.{SCHEMA}.{TABLE_NAME}_profile_metrics"
BASELINE_FULL = f"{CATALOG}.{SCHEMA}.{BASELINE_TABLE}"
OUTPUT_SCHEMA = f"{CATALOG}.{SCHEMA}"
