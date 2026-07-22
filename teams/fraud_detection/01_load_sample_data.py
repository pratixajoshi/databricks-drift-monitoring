"""
Fraud Detection Team — Notebook 1: Load sample data.

Loads the Kaggle Credit Card Fraud dataset into the fraud_predictions inference
log table that the platform team created, then simulates a model scoring each
transaction so Lakehouse Monitoring has real data to analyse.

WHO RUNS THIS: The fraud detection team runs this once to populate the demo data.
               In production, your live scoring pipeline writes directly to the
               inference table — this notebook is only needed for the demo.

DATASET: Kaggle 'Credit Card Fraud Detection' (ULB Machine Learning Group)
  - 284,807 transactions, September 2013, European cardholders
  - 492 frauds (0.173% positive rate) — highly imbalanced
  - Features V1-V28 are PCA components (original features anonymized)
  - Only Time (seconds from first transaction) and Amount are raw

DOWNLOAD: kaggle datasets download -d mlg-ulb/creditcardfraud
  Then upload creditcard.csv to DBFS or a UC Volume (see TEAM_GUIDE.md Step 2).
"""

import logging
import sys
from datetime import datetime

from pyspark.sql import functions as F

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# spark, dbutils — injected automatically by the Databricks notebook runtime

CSV_PATH = "/Volumes/irs_analytics/raw/datasets/creditcard.csv"

# ── Load raw Kaggle CSV ───────────────────────────────────────────────────────
logger.info("Reading Kaggle dataset from: %s", CSV_PATH)
raw = spark.read.csv(CSV_PATH, header=True, inferSchema=True)
row_count = raw.count()
fraud_count = raw.filter("Class=1").count()
logger.info("Rows: %s  |  Fraud rate: %.4f%%", f"{row_count:,}", fraud_count / row_count * 100)

# ── Simulate realistic timestamps (spread across 2024) ───────────────────────
# Original dataset "Time" column = seconds elapsed since first transaction.
# We convert this to actual timestamps starting 2024-01-01.
BASE_TS = datetime(2024, 1, 1)

scored = (
    raw
    .withColumn(
        config.TIMESTAMP_COL,
        F.to_timestamp(
            F.from_unixtime(F.col("Time") + F.lit(int(BASE_TS.timestamp())))
        )
    )
    .withColumn("transaction_id", F.expr("uuid()"))
    # Simulate a model: logistic combination of top drift-sensitive features
    # (In production this would be MLflow model.predict())
    .withColumn(
        config.PREDICTION_COL,
        F.greatest(
            F.lit(0.0),
            F.least(
                F.lit(1.0),
                F.lit(0.5)
                + F.col("V14") * F.lit(-0.12)
                + F.col("V17") * F.lit(-0.10)
                + F.col("V12") * F.lit(-0.09)
                + F.col("V10") * F.lit(-0.08)
                + F.col("Amount") * F.lit(0.0001)
            )
        )
    )
    .withColumn(
        "fraud_decision",
        F.when(F.col(config.PREDICTION_COL) >= 0.5, "FRAUD").otherwise("LEGITIMATE")
    )
    .withColumn(config.MODEL_ID_COL, F.lit("v3.1"))
    .withColumn(config.LABEL_COL, F.col("Class").cast("int"))
    .withColumn("scored_by", F.lit("batch_scoring_job_20240101"))
    .withColumn("ingested_ts", F.current_timestamp())
    .select(
        "transaction_id", config.TIMESTAMP_COL,
        "V1","V2","V3","V4","V5","V6","V7","V8","V9","V10",
        "V11","V12","V13","V14","V15","V16","V17","V18","V19","V20",
        "V21","V22","V23","V24","V25","V26","V27","V28",
        "Amount",
        config.PREDICTION_COL, "fraud_decision", config.MODEL_ID_COL,
        config.LABEL_COL, "scored_by", "ingested_ts"
    )
)

# ── Write to inference log table ──────────────────────────────────────────────
scored.write.format("delta").mode("append").saveAsTable(config.FULL_TABLE)
written = scored.count()
logger.info("Written %s rows to %s", f"{written:,}", config.FULL_TABLE)

# ── Quick sanity check ────────────────────────────────────────────────────────
logger.info("Sanity check — scoring distribution:")
spark.sql(f"""
  SELECT
    fraud_decision,
    COUNT(*)                                    AS n,
    ROUND(AVG({config.PREDICTION_COL}), 4)      AS avg_score,
    SUM({config.LABEL_COL})                     AS actual_fraud_count
  FROM {config.FULL_TABLE}
  GROUP BY fraud_decision
  ORDER BY fraud_decision
""").show()
