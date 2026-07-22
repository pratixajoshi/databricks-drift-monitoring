# Platform Engineer Guide

This guide covers everything the platform team is responsible for. A use-case data
scientist should not need to read this — they have [`TEAM_GUIDE.md`](TEAM_GUIDE.md).

---

## Your Role

The platform team sets up shared monitoring infrastructure once per model. After that,
the data scientist team uses it independently. Your deliverables are:

1. **Unity Catalog schema** — a shared namespace and access grants for the team
2. **Lakehouse Monitoring registration** — the monitor that auto-computes all statistics
3. **Dashboards** — pre-built SQL views into the auto-generated metrics tables
4. **Daily workflow job** — scheduled trigger and alert pipeline

You do **not** create the team's inference/scoring table. That table is owned by the
data science team and written to by their scoring pipeline. Your job is to register
a monitor *on top of* it. If the team's table does not fit the monitoring requirements
(see below), you may create a lightweight derived Delta table from it.

You do not write statistical code. Databricks handles all drift computation.

---

## What Your Team Needs to Provide

Before you can register a monitor, get these four things from the data science team:

| What you need | Example | Notes |
|---|---|---|
| Their scoring table full name | `irs_analytics.fraud_monitoring.fraud_predictions` | Three-part Unity Catalog name |
| Timestamp column | `transaction_ts` | Must be `TIMESTAMP` type |
| Prediction column | `fraud_score` | `DOUBLE` for regression/probability; `STRING` for class labels |
| Label column (optional) | `is_fraud_actual` | Enables AUC/recall/precision metrics; can be null/absent |

If their table does not have a `TIMESTAMP` column, or ground-truth labels are
stored in a separate table, create a monitoring-specific derived table:

```sql
-- Example: join scoring results with labels from a separate resolution table
CREATE OR REPLACE TABLE irs_analytics.fraud_monitoring.fraud_predictions_for_monitoring
USING DELTA AS
SELECT
  s.transaction_id,
  s.scored_at          AS transaction_ts,   -- rename to satisfy TIMESTAMP requirement
  s.fraud_probability  AS fraud_score,
  s.model_version,
  s.feature_1, s.feature_2,                 -- include the features you want to drift-monitor
  r.outcome            AS is_fraud_actual    -- join in ground truth from resolution table
FROM scoring_results s
LEFT JOIN case_resolutions r
  ON s.transaction_id = r.transaction_id
 AND r.resolved_at < s.scored_at + INTERVAL 7 DAYS;
```

Register the monitor on this derived table, not the raw scoring table. The data
science team still owns and writes to their original table — this is just a
monitoring-optimised view of it.

---

## What Databricks Auto-Generates (you never create these)

When you register a monitor with `01_setup_monitor.py`, Databricks automatically
creates two Delta output tables. These appear in Unity Catalog under your schema:

### `{catalog}.{schema}.{table_name}_profile_metrics`

One row per column per time window. Contains:

| Column | Description |
|---|---|
| `window_start`, `window_end` | Time window bounds |
| `granularity` | `'1 day'` or `'1 week'` (you configure this) |
| `column_name` | Feature name — or an accuracy metric name (see below) |
| `data_type` | `DoubleType`, `StringType`, or `MetricType` (for accuracy rows) |
| `avg`, `stddev`, `min`, `max`, `median` | Descriptive statistics |
| `num_nulls`, `percent_null` | Data quality indicators |
| `quantiles` | Array of 1000 percentile values |

**Accuracy metric rows** (written when `label_col` is configured):
When an InferenceLog monitor has a label column, Databricks also writes rows
where `column_name` = the metric name and `avg` = the metric value:

| `column_name` value | What it measures |
|---|---|
| `roc_auc_score` | Discrimination ability (threshold-independent) |
| `f1_score` | Harmonic mean of precision and recall |
| `precision` | Of flagged positives, fraction that were real |
| `recall` | Of actual positives, fraction the model caught |
| `log_loss` | Calibration quality (lower = better) |
| `accuracy_score` | Overall correct rate (misleading for imbalanced classes) |

Query example:
```sql
SELECT window_start, ROUND(avg, 4) AS auc_value
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE column_name = 'roc_auc_score'
  AND granularity = '1 week'
ORDER BY window_start;
```

### `{catalog}.{schema}.{table_name}_drift_metrics`

One row per column per time window — statistical test results vs the baseline table.

| Column | Description |
|---|---|
| `window_start`, `window_end`, `granularity` | Time window |
| `drift_type` | `'BASELINE'` (vs baseline table) or `'CONSECUTIVE'` (vs prior window) |
| `column_name` | Feature being tested |
| `data_type` | `DoubleType` or `StringType` |
| `population_stability_index` | PSI (numeric: <0.10 stable, <0.20 moderate, ≥0.20 significant) |
| `ks_statistic`, `ks_pvalue` | KS test (numeric columns only) |
| `wasserstein_distance` | Earth mover's distance (numeric columns only) |
| `chi_squared_statistic`, `chi_squared_pvalue` | Chi-squared test (categorical only) |
| `tv_distance` | Total Variation distance (categorical only) |
| `js_distance` | Jensen-Shannon distance (categorical only) |
| `l_infinity_distance` | L-infinity distance (categorical only) |

Query example:
```sql
SELECT column_name,
       ROUND(population_stability_index, 4) AS psi,
       CASE
         WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
         WHEN population_stability_index >= 0.10 THEN 'MODERATE'
         ELSE 'STABLE'
       END AS severity
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type = 'BASELINE' AND granularity = '1 day'
ORDER BY psi DESC NULLS LAST;
```

---

## Platform Setup Sequence

Run these steps once per model or team you onboard. See
[`DATABRICKS_DEPLOYMENT.md`](DATABRICKS_DEPLOYMENT.md) for the full step-by-step
deployment guide with all commands.

### Step 1 — Create the Unity Catalog namespace

```sql
-- Run in a Databricks SQL worksheet
CREATE CATALOG IF NOT EXISTS irs_analytics;
CREATE SCHEMA IF NOT EXISTS irs_analytics.fraud_monitoring;
```

Grant `USE SCHEMA` and `SELECT` on the schema to the data science team.
Grant `CAN MANAGE` on the catalog to yourself (required to create monitors).

### Step 2 — Confirm the team's scoring table (or create a derived monitoring table)

The data science team already has a table where their scoring pipeline writes predictions.
You register a monitor on that table — you do not create it.

Ask the team for: their table's full name, and which columns map to timestamp, prediction
score, and ground-truth label (see "What Your Team Needs to Provide" above).

`platform/02_create_inference_table.py` is the **fraud detection demo** table definition —
it creates a concrete example table for the Kaggle demo use case. Use it as a reference
for what columns Lakehouse Monitoring expects. For a real team onboarding, adapt the
column names and types to their model's actual schema, or work with their existing table
directly.

If a monitoring-specific derived table is needed (e.g. to join in labels from a separate
table), create it using the pattern in "What Your Team Needs to Provide" above, then
register the monitor on the derived table.

### Step 3 — Register the Lakehouse Monitoring monitor (`platform/01_setup_monitor.py`)

Edit **`config.py`** (repo root) — this is the single source of truth for all
table names, column names, and thresholds. Fill in the PLATFORM CONFIG section:

```python
# ── from config.py — PLATFORM CONFIG section ─────────────────────────────────
CATALOG        = "irs_analytics"
SCHEMA         = "fraud_monitoring"      # schema where output tables land
TABLE_NAME     = "fraud_predictions"     # the inference log table to monitor
BASELINE_TABLE = "fraud_baseline_2024"   # reference distribution table
TIMESTAMP_COL  = "transaction_ts"        # TIMESTAMP column name
LABEL_COL      = "is_fraud_actual"       # ground-truth label column (optional)
PREDICTION_COL = "fraud_score"           # model output column
MODEL_ID_COL   = "model_version"         # version column for per-version analysis
GRANULARITIES  = ["1 day", "1 week"]     # time windows for drift aggregation
```

`platform/01_setup_monitor.py` imports all values from `config.py` — you do not
edit the notebook itself.

Run the notebook once. If a monitor already exists on the table, Databricks returns
a `RESOURCE_ALREADY_EXISTS` error — that is expected and safe to ignore.

**What happens when you run it:**
- Databricks registers the InferenceLog monitor on the table
- On first scheduled refresh (or when manually triggered), Databricks creates:
  - `{catalog}.{schema}.{table_name}_profile_metrics`
  - `{catalog}.{schema}.{table_name}_drift_metrics`
- A draft Lakeview dashboard is auto-generated at `/Shared/monitoring/{TABLE_NAME}/`

### Step 4 — Trigger the first monitoring refresh

A **Lakehouse Monitoring refresh** is the process where Databricks:
1. Reads the current state of the inference log table
2. Splits rows into time windows (`'1 day'`, `'1 week'`)
3. Computes all statistical tests (PSI, KS, chi-squared, etc.) for each feature per window
4. Writes results to the two output Delta tables
5. Updates the auto-generated Lakeview dashboard

Refreshes run automatically on the schedule you configure, but you can also trigger
one manually via the UI or SDK:

```python
from databricks.sdk import WorkspaceClient
w = WorkspaceClient()
refresh = w.quality_monitors.run_refresh(
    table_name="irs_analytics.fraud_monitoring.fraud_predictions"
)
print(f"Refresh ID: {refresh.refresh_id}")
```

Or via the UI: **Catalog → your table → Data Quality tab → Refresh now**.

For ~280k rows the refresh takes 5–15 minutes.

### Step 5 — Set up dashboards (`dashboards/`)

The `dashboards/` directory contains SQL that the data science team uses. You are
responsible for deploying them to the workspace.

**What the platform team creates:**

| File | What it creates | Who uses it |
|---|---|---|
| `01_feature_drift_overview.sql` | Dashboard: PSI heatmap, top drifted features, 90-day trend | Data scientist (reads daily) |
| `02_model_performance_drift.sql` | Dashboard: AUC/F1/recall trends, model version comparison | Data scientist (reads weekly) |
| `03_data_quality_profile.sql` | Dashboard: null rates, volume, distribution stats | Data scientist (reads daily) |
| `04_alert_rules.sql` | 5 SQL Alert queries: PSI breach, AUC drop, null spike, ingestion gap | Platform team configures; data scientist receives notifications |
| `05_workflow_job.yaml` | Databricks Asset Bundle: daily scoring → refresh → check alerts | Platform team deploys; runs automatically |

**To deploy:**

1. In Databricks, go to **SQL → Dashboards → Create Dashboard** for each `.sql` file
2. Add one widget per `-- ── Widget N` block in the file
3. Set the data source to your SQL warehouse
4. For the alerts in `04_alert_rules.sql`: go to **SQL → Alerts → New Alert**,
   paste each query block, set trigger to "Value > 0", add a notification destination

**Auto-generated dashboard:** Databricks creates a draft Lakeview dashboard automatically
at `/Shared/monitoring/{TABLE_NAME}/` when the monitor is first registered. The SQL in
`dashboards/` extends that auto-dashboard with additional views and alert logic.

### Step 6 — Deploy the daily workflow (`dashboards/05_workflow_job.yaml`)

```bash
pip install databricks-cli
databricks configure --token
databricks bundle deploy
databricks bundle run fraud_drift_monitoring
```

This schedules a 3-task job: score transactions → trigger monitoring refresh → check alerts.

---

## Onboarding a New Team

When a new team (e.g. compliance scoring) wants drift monitoring on their model:

1. **Get from them** (see "What Your Team Needs to Provide" above):
   - Full name of their scoring/inference table
   - Timestamp column name
   - Prediction score column name
   - Label column name (if they have ground truth)

2. **Create their schema:**
   ```sql
   CREATE SCHEMA IF NOT EXISTS irs_analytics.compliance_monitoring;
   GRANT USE SCHEMA ON SCHEMA irs_analytics.compliance_monitoring TO <team-group>;
   ```

3. **If their table needs adapting** (e.g. labels in a separate table, wrong column types),
   create a derived monitoring table (see "What Your Team Needs to Provide" for the pattern).

4. **Edit `config.py`** with their values, then run `platform/01_setup_monitor.py` once:
   ```python
   CATALOG        = "irs_analytics"
   SCHEMA         = "compliance_monitoring"
   TABLE_NAME     = "compliance_score_log"   # their scoring table (or derived monitoring table)
   BASELINE_TABLE = "compliance_baseline_q1"
   TIMESTAMP_COL  = "scored_at"
   PREDICTION_COL = "compliance_score"
   LABEL_COL      = "actual_outcome"         # or None if not available
   ```

5. **Share** the auto-generated Lakeview dashboard URL with them, and point them to
   `TEAM_GUIDE.md`.

6. **Grant** them `SELECT` on `{catalog}.{schema}.{table_name}_profile_metrics` and
   `{catalog}.{schema}.{table_name}_drift_metrics`, and `CAN VIEW` on dashboards.

The team then fills in the TEAM CONFIG section of `config.py`
(specifically: `CRITICAL_NUMERIC_FEATURES`, `CRITICAL_CATEGORICAL_FEATURES`,
`AUC_ALERT_BELOW`, and `RECALL_DROP_ALERT`) and schedules `run_refresh_and_check.py`.
That is their only operational responsibility.

---

## Permissions Summary

| Permission | Required for | Where |
|---|---|---|
| `CAN MANAGE` on catalog | Creating monitors | Databricks Admin → Unity Catalog |
| `USE SCHEMA` + `CREATE TABLE` | Creating inference log tables | GRANT on schema |
| `CAN RUN` on SQL warehouse | Running refresh | Workspace admin |
| `CAN MANAGE` on workflow job | Deploying the daily job | Job owner or admin |

Data scientists need only `SELECT` on the profile/drift metric tables plus `CAN VIEW`
on the dashboards. They do not need monitor management permissions.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `RESOURCE_ALREADY_EXISTS` on monitor create | Monitor already registered | Safe to ignore — monitor is active |
| Drift table is empty after refresh | Baseline table has 0 rows | Populate baseline before registering monitor |
| All PSI values are NULL | Monitor ran before baseline table populated | Re-trigger refresh after baseline is loaded |
| `RESOURCE_DOES_NOT_EXIST` | Inference table doesn't exist yet | Run `02_create_inference_table.py` first |
| `ModuleNotFoundError: databricks.sdk` | SDK not installed on cluster | Add `%pip install databricks-sdk>=0.68.0` as first cell |
| Dashboard shows no data | Wrong catalog prefix in queries | Update dashboard SQL to use your actual catalog name |
