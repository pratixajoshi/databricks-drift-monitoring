"""
TEAM NOTEBOOK — Daily drift check for a use-case data science team.

Runs after the Lakehouse Monitoring refresh each night. Does four things:
  1. Triggers a monitoring refresh (Databricks recomputes all drift + performance metrics)
  2. Reports ALL features with significant data drift from the drift_metrics table
  3. Alerts if any CRITICAL features breached PSI thresholds (config.CRITICAL_NUMERIC_FEATURES
     / config.CRITICAL_CATEGORICAL_FEATURES)
  4. Alerts if AUC or recall dropped beyond configured thresholds
     (config.AUC_ALERT_BELOW, config.RECALL_DROP_ALERT)

CUSTOMIZE: Edit config.py — that is the only file your team needs to change.
All statistical computation is done by Databricks — no statistics code here.
"""

# ── Cell 1: ensure SDK version ────────────────────────────────────────────────
# %pip install databricks-sdk>=0.68.0
# dbutils.library.restartPython()
# ─────────────────────────────────────────────────────────────────────────────

import logging
import sys
import time

from databricks.sdk import WorkspaceClient

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# spark — injected automatically by the Databricks notebook runtime

# ── Step 1: Trigger a monitoring refresh ─────────────────────────────────────
# Databricks reads the inference table, computes all drift statistics per feature
# per time window vs the baseline, and writes results to the two output tables.
# Typically takes 5–15 min for ~280k rows.
w = WorkspaceClient()
logger.info("Triggering Lakehouse Monitoring refresh on: %s", config.FULL_TABLE)
refresh = w.quality_monitors.run_refresh(table_name=config.FULL_TABLE)
logger.info("Refresh triggered — id=%s  state=%s", refresh.refresh_id, refresh.state)

while refresh.state.value in ("PENDING", "RUNNING"):
    time.sleep(60)
    refresh = w.quality_monitors.get_refresh(
        table_name=config.FULL_TABLE, refresh_id=refresh.refresh_id
    )
    logger.info("  ... refresh state: %s", refresh.state)

logger.info("Refresh complete — final state: %s", refresh.state)

# ── Step 2: Show ALL features with significant data drift ─────────────────────
# Databricks auto-generates drift_metrics with these columns (among others):
#   column_name                  — feature name
#   data_type                    — DoubleType (numeric) or StringType (categorical)
#   drift_type                   — BASELINE (vs baseline table) or CONSECUTIVE
#   population_stability_index   — PSI (numeric columns)
#   ks_test.statistic / .pvalue  — KS test (numeric columns)
#   chi_squared_test.pvalue      — chi-squared test (categorical columns)
#   wasserstein_distance         — earth mover's distance (numeric columns)
#   tv_distance / js_distance    — Total Variation / Jensen-Shannon (categorical)

logger.info("Querying drift metrics for all features...")
drifted_features = spark.sql(f"""
  SELECT
    column_name,
    data_type,
    ROUND(population_stability_index, 4)  AS psi,
    ROUND(ks_test.pvalue, 4)              AS ks_pvalue,
    ROUND(chi_squared_test.pvalue, 4)     AS chi2_pvalue,
    ROUND(wasserstein_distance, 4)        AS wasserstein,
    CASE
      WHEN population_stability_index >= {config.PSI_SIGNIFICANT} THEN 'SIGNIFICANT'
      WHEN population_stability_index >= {config.PSI_MODERATE}    THEN 'MODERATE'
      ELSE 'STABLE'
    END                                   AS psi_severity
  FROM {config.DRIFT_TABLE}
  WHERE drift_type  = 'BASELINE'
    AND granularity = '1 day'
    AND window.end  = (SELECT MAX(window.end) FROM {config.DRIFT_TABLE} WHERE granularity = '1 day')
  ORDER BY population_stability_index DESC NULLS LAST
""")

logger.info("All features — drift results (most drifted first):")
drifted_features.show(40, truncate=False)

# ── Step 3: Show accuracy metrics for the latest week ─────────────────────────
# profile_metrics includes accuracy metric rows (column_name = metric name, avg = value)
# when is_fraud_actual (or your label column) has been populated for the window.
logger.info("Querying model performance metrics...")
performance = spark.sql(f"""
  SELECT
    window.start        AS window_start,
    column_name         AS metric,
    ROUND(avg, 4)       AS value,
    model_id_col        AS model_version
  FROM {config.PROFILE_TABLE}
  WHERE column_name IN ('roc_auc_score', 'f1_score', 'precision', 'recall', 'log_loss')
    AND granularity = '1 week'
  ORDER BY window.start DESC, column_name
  LIMIT 20
""")

logger.info("Model performance metrics (latest weeks):")
performance.show(truncate=False)

# ── Step 4: Alert on critical feature drift ───────────────────────────────────
numeric_cols_sql   = ", ".join(f"'{c}'" for c in config.CRITICAL_NUMERIC_FEATURES)
categoric_cols_sql = ", ".join(f"'{c}'" for c in config.CRITICAL_CATEGORICAL_FEATURES)

critical_drift = spark.sql(f"""
  SELECT column_name, data_type, ROUND(population_stability_index, 4) AS psi
  FROM {config.DRIFT_TABLE}
  WHERE drift_type  = 'BASELINE'
    AND granularity = '1 day'
    AND window.end  = (SELECT MAX(window.end) FROM {config.DRIFT_TABLE} WHERE granularity = '1 day')
    AND population_stability_index >= {config.PSI_SIGNIFICANT}
    AND column_name IN ({numeric_cols_sql}, {categoric_cols_sql})
""").collect()

if critical_drift:
    alert_msg = (
        f"DATA DRIFT ALERT — {len(critical_drift)} critical feature(s) "
        f"breached PSI >= {config.PSI_SIGNIFICANT}:\n"
        + "\n".join(f"  {r.column_name} ({r.data_type}): PSI={r.psi}" for r in critical_drift)
    )
    logger.warning(alert_msg)
    # In production: send to Slack / email / PagerDuty via Databricks notification
    # dbutils.notebook.exit(json.dumps({"status": "DRIFT_ALERT", "details": alert_msg}))
else:
    logger.info(
        "Data drift OK — all critical features stable (PSI < %s)", config.PSI_SIGNIFICANT
    )

# ── Step 5: Alert on model performance drop ───────────────────────────────────
# Query the two most recent weekly windows so we can compare recall across them.
perf_rows = spark.sql(f"""
  SELECT
    window.start          AS window_start,
    column_name           AS metric,
    ROUND(avg, 4)         AS value
  FROM {config.PROFILE_TABLE}
  WHERE column_name IN ('roc_auc_score', 'recall')
    AND granularity = '1 week'
  ORDER BY window.start DESC
  LIMIT 4
""").collect()

# Index by metric name, keeping the latest value (rows already ordered DESC)
latest = {}
prior  = {}
for row in perf_rows:
    if row.metric not in latest:
        latest[row.metric] = row.value
    elif row.metric not in prior:
        prior[row.metric] = row.value

if not latest:
    logger.info(
        "No performance metric rows found — label column may not be populated yet for this window"
    )
else:
    # AUC check
    if "roc_auc_score" in latest:
        auc = latest["roc_auc_score"]
        if auc < config.AUC_ALERT_BELOW:
            logger.error(
                "CONCEPT DRIFT ALERT — AUC=%.4f dropped below threshold %.4f",
                auc, config.AUC_ALERT_BELOW,
            )
            # dbutils.notebook.exit(json.dumps({"status": "AUC_ALERT", "auc": auc}))
        else:
            logger.info(
                "Model AUC OK — AUC=%.4f (threshold=%.4f)", auc, config.AUC_ALERT_BELOW
            )

    # Recall check — compare latest window to prior window
    if "recall" in latest and "recall" in prior:
        recall_drop = prior["recall"] - latest["recall"]
        if recall_drop > config.RECALL_DROP_ALERT:
            logger.error(
                "CONCEPT DRIFT ALERT — Recall dropped %.4f points (%.4f → %.4f), "
                "threshold=%.4f. Fraud may be slipping through undetected.",
                recall_drop, prior["recall"], latest["recall"], config.RECALL_DROP_ALERT,
            )
        else:
            logger.info(
                "Recall OK — drop=%.4f (%.4f → %.4f, threshold=%.4f)",
                recall_drop, prior["recall"], latest["recall"], config.RECALL_DROP_ALERT,
            )
    elif "recall" in latest:
        logger.info(
            "Recall=%.4f (only one window available; need two windows to compute drop)",
            latest["recall"],
        )
