"""
Platform Notebook 2 of 2: Create the inference log table schema.

The data science team writes one row per scored transaction into this table.
Lakehouse Monitoring reads it on each refresh.

Schema maps directly to the Kaggle Credit Card Fraud dataset
(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud):
  - 28 PCA-transformed features (V1-V28) + Amount + Time
  - Added: model outputs, run metadata, ground-truth label (filled T+7 days)

Table and column names are sourced from config.py.
"""

import logging
import sys

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# spark — injected automatically by the Databricks notebook runtime

# ── Inference log table ───────────────────────────────────────────────────────
logger.info("Creating inference log table: %s", config.FULL_TABLE)

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {config.FULL_TABLE} (

  -- Row identity
  transaction_id   STRING    NOT NULL COMMENT 'Unique transaction key',
  {config.TIMESTAMP_COL}  TIMESTAMP NOT NULL COMMENT 'UTC timestamp of transaction',

  -- Raw features (PCA-anonymized in the public dataset)
  V1  DOUBLE, V2  DOUBLE, V3  DOUBLE, V4  DOUBLE, V5  DOUBLE,
  V6  DOUBLE, V7  DOUBLE, V8  DOUBLE, V9  DOUBLE, V10 DOUBLE,
  V11 DOUBLE, V12 DOUBLE, V13 DOUBLE, V14 DOUBLE, V15 DOUBLE,
  V16 DOUBLE, V17 DOUBLE, V18 DOUBLE, V19 DOUBLE, V20 DOUBLE,
  V21 DOUBLE, V22 DOUBLE, V23 DOUBLE, V24 DOUBLE, V25 DOUBLE,
  V26 DOUBLE, V27 DOUBLE, V28 DOUBLE,
  Amount          DOUBLE    COMMENT 'Transaction amount USD',

  -- Model outputs
  {config.PREDICTION_COL}  DOUBLE    COMMENT 'Model fraud probability 0.0-1.0',
  fraud_decision           STRING    COMMENT 'FRAUD | LEGITIMATE (threshold 0.5)',
  {config.MODEL_ID_COL}    STRING    COMMENT 'Registered model version, e.g. v3.1',

  -- Ground truth (populated T+7 days from case resolution)
  {config.LABEL_COL}       INT       COMMENT '1=confirmed fraud, 0=legitimate, NULL=pending',

  -- Lineage
  scored_by       STRING    COMMENT 'Scoring job run ID',
  ingested_ts     TIMESTAMP COMMENT 'When row was written to this table'
)
USING DELTA
PARTITIONED BY (CAST({config.TIMESTAMP_COL} AS DATE))
TBLPROPERTIES (
  'delta.enableChangeDataFeed' = 'true',
  'quality'                    = 'gold'
)
COMMENT 'Fraud model inference log — monitored by Lakehouse Monitoring'
""")

# ── Baseline table (Q1 2024 actuals, used as drift reference) ─────────────────
logger.info("Creating baseline table: %s", config.BASELINE_FULL)

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {config.BASELINE_FULL}
  AS SELECT * FROM {config.FULL_TABLE}
  WHERE {config.TIMESTAMP_COL} BETWEEN '2024-01-01' AND '2024-03-31'
    AND {config.LABEL_COL} IS NOT NULL
""")

logger.info("Tables ready: %s and %s", config.FULL_TABLE, config.BASELINE_FULL)
