"""
Platform Notebook 1 of 2: Register the Lakehouse Monitor on the inference table.

WHO RUNS THIS: The platform team runs this ONCE per model/table.

WHAT IT DOES:
  - Registers a Databricks Lakehouse Monitoring InferenceLog monitor on the
    inference log table configured in config.py.
  - Databricks then auto-creates two Delta tables on every scheduled refresh:
      {catalog}.{schema}.{table}_profile_metrics
      {catalog}.{schema}.{table}_drift_metrics
  - Databricks also auto-generates a Lakeview dashboard linked to those tables.

REQUIRES: databricks-sdk >= 0.68.0  (pre-bundled in DBR 17.x; %pip below ensures
          the correct minimum version if the bundled SDK is older)
"""

# ── Cell 1: ensure SDK version ────────────────────────────────────────────────
# %pip install databricks-sdk>=0.68.0
# dbutils.library.restartPython()
# ─────────────────────────────────────────────────────────────────────────────

import logging
import sys

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import (
    MonitorInferenceLog,
    MonitorInferenceLogProblemType,
)

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

# ── Register the monitor ──────────────────────────────────────────────────────
w = WorkspaceClient()

logger.info("Registering Lakehouse Monitoring on table: %s", config.FULL_TABLE)

monitor = w.quality_monitors.create(
    table_name=config.FULL_TABLE,
    output_schema_name=config.OUTPUT_SCHEMA,
    assets_dir=f"/Shared/monitoring/{config.TABLE_NAME}",
    baseline_table_name=config.BASELINE_FULL,
    inference_log=MonitorInferenceLog(
        problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
        prediction_col=config.PREDICTION_COL,
        label_col=config.LABEL_COL,
        model_id_col=config.MODEL_ID_COL,
        timestamp_col=config.TIMESTAMP_COL,
        granularities=config.GRANULARITIES,
    ),
)

logger.info("Monitor created — version: %s", monitor.monitor_version)
logger.info("Auto-generated dashboard ID: %s", monitor.dashboard_id)
logger.info("Output tables created automatically by Databricks:")
logger.info("  Profile : %s_profile_metrics", config.OUTPUT_SCHEMA + "." + config.TABLE_NAME)
logger.info("  Drift   : %s_drift_metrics",   config.OUTPUT_SCHEMA + "." + config.TABLE_NAME)
