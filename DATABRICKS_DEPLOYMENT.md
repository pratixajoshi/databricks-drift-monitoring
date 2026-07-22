# Deploying to Databricks E2

This guide walks from a fresh git clone to a fully running drift monitoring
pipeline in your Databricks workspace. No prior Lakehouse Monitoring experience required.

Each step is labelled with the role responsible:
- **[Platform Engineer]** — one-time infrastructure setup; do this once per model
- **[Data Scientist]** — team-specific steps; done after the platform setup is complete

---

## Prerequisites

| Requirement | Who needs it | Notes |
|---|---|---|
| Databricks Runtime 17.3 ML or later | Platform Engineer | Spark 3.5, Python 3.12 |
| Unity Catalog enabled | Platform Engineer | Required for Lakehouse Monitoring output tables |
| A Unity Catalog catalog + schema | Platform Engineer | e.g. `irs_analytics.fraud_monitoring` |
| Workspace-level `CAN MANAGE` on the catalog | Platform Engineer | Needed to create monitors |
| `databricks-sdk >= 0.68.0` | Platform Engineer | Install via `%pip` in notebook |
| `SELECT` on the drift/profile metrics tables | Data Scientist | Granted by platform team |
| `CAN VIEW` on the dashboards | Data Scientist | Granted by platform team |

---

## Step 1 — Import this repo into Databricks `[Platform Engineer]`

### Option A: Git Folders (recommended)

1. In your Databricks workspace sidebar, click **Workspace → your username → Add → Git folder**
2. Paste your repo URL, choose branch `main`
3. The folder appears as `/Users/<you>/drift_monitoring/`

All `.py` files are importable as notebooks. Databricks renders them with cell
separators at each `# ──` comment block.

### Option B: Manual upload

Upload each `.py` file from `platform/` and `teams/fraud_detection/` individually
via **Workspace → Import**.

---

## Step 2 — Get the Kaggle dataset `[Data Scientist — fraud detection team only]`

The fraud demo uses the publicly available
[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
(284,807 rows, 30 MB). You need a free Kaggle account to download it.

**Download and upload to a Unity Catalog Volume:**

```bash
# On your laptop:
pip install kaggle
kaggle datasets download -d mlg-ulb/creditcardfraud
unzip creditcardfraud.zip   # produces creditcard.csv
```

Then in Databricks:

1. Navigate to **Catalog → irs_analytics → raw → datasets** (create Volume if needed)
2. Click **Upload to this Volume** → select `creditcard.csv`
3. The file lands at `/Volumes/irs_analytics/raw/datasets/creditcard.csv`

That path is already set in `teams/fraud_detection/01_load_sample_data.py`.

---

## Step 3 — Create the catalog/schema `[Platform Engineer]`

Run this in a Databricks SQL worksheet or notebook before anything else:

```sql
CREATE CATALOG IF NOT EXISTS irs_analytics;
CREATE SCHEMA IF NOT EXISTS irs_analytics.fraud_monitoring;
CREATE SCHEMA IF NOT EXISTS irs_analytics.raw;
CREATE VOLUME IF NOT EXISTS irs_analytics.raw.datasets;
```

---

## Step 4 — Run the platform notebooks in order `[Platform Engineer]`

Open each notebook and add this cell at the top, then run it first:

```python
%pip install databricks-sdk>=0.68.0
dbutils.library.restartPython()
```

Then run the notebooks **in this order**:

### 4a. `platform/02_create_inference_table.py` `[Platform Engineer]`
Creates the `fraud_predictions` inference log table and the baseline table schema.
Run once. Expected output:
```
Tables ready.
```

### 4b. `teams/fraud_detection/01_load_sample_data.py` `[Data Scientist — fraud detection team only]`
Reads `creditcard.csv` from the Volume, simulates model scoring, writes
284,807 rows to `fraud_predictions`. In production, your live scoring pipeline
does this continuously — this notebook is only for the demo.
Expected output:
```
Rows: 284,807  |  Fraud rate: 0.1727%
Written 284,807 rows to fraud_predictions
+---------------+------+----------+-------------------+
|fraud_decision |     n|avg_score |actual_fraud_count |
+---------------+------+----------+-------------------+
|FRAUD          |   327|    0.6821|                327|
|LEGITIMATE     |284480|    0.4891|                165|
+---------------+------+----------+-------------------+
```

### 4c. `platform/01_setup_monitor.py` `[Platform Engineer]`
Registers the Lakehouse Monitoring InferenceLog monitor on `fraud_predictions`.
Run once per table. Expected output:
```
Monitor created: 1
Dashboard:       <dashboard-id>

Output tables created automatically by Databricks:
  Profile : irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
  Drift   : irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
```

> **If you get a "monitor already exists" error:** the monitor was already
> registered. Skip this step — it's idempotent once created.

---

## Step 5 — Trigger the first monitoring refresh `[Platform Engineer]`

After creating the monitor, Databricks schedules automatic refreshes. To run
one immediately:

```python
# In any notebook or the Databricks SDK:
from databricks.sdk import WorkspaceClient
w = WorkspaceClient()
refresh = w.quality_monitors.run_refresh(
    table_name="irs_analytics.fraud_monitoring.fraud_predictions"
)
print(f"Refresh ID: {refresh.refresh_id}")
```

Or in the UI: **Catalog → irs_analytics → fraud_monitoring → fraud_predictions
→ Data Quality tab → Refresh now**.

The refresh takes 5–15 minutes for 284k rows. When it completes, two tables
appear in Unity Catalog:

```
irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
```

---

## Step 6 — Verify the output tables `[Platform Engineer]`

Run this in a Databricks SQL worksheet to confirm data landed:

```sql
-- Should return rows for every feature (V1-V28, Amount, fraud_score, etc.)
SELECT column_name, data_type, COUNT(*) AS row_count
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
GROUP BY column_name, data_type
ORDER BY column_name;

-- Check PSI values
SELECT column_name,
       ROUND(population_stability_index, 4) AS psi,
       CASE
         WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
         WHEN population_stability_index >= 0.10 THEN 'MODERATE'
         ELSE 'STABLE'
       END AS severity
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type = 'BASELINE' AND granularity = '1 day'
ORDER BY psi DESC NULLS LAST
LIMIT 10;
```

---

## Step 7 — Import the SQL dashboards `[Platform Engineer]`

1. In Databricks, go to **SQL → Dashboards → Create Dashboard**
2. For each file in `dashboards/01_*.sql` through `dashboards/03_*.sql`:
   - Create a new dashboard
   - Add a SQL widget for each `-- ── Widget N` block in the file
   - Set the data source to your SQL warehouse
   - Replace `fraud_monitoring.` with `irs_analytics.fraud_monitoring.` in the table names

> **Tip:** Databricks auto-generates a draft Lakeview dashboard when the monitor
> is created. Find it at **Workspace → /Shared/monitoring/fraud_predictions/**.
> The queries in `dashboards/` extend that auto-dashboard with additional views.

---

## Step 8 — Set up SQL Alerts `[Platform Engineer]`

For each query block in `dashboards/04_alert_rules.sql`:

1. Go to **SQL → Alerts → New Alert**
2. Paste the query
3. Set trigger condition: **"Value is greater than 0"** on the first result column
4. Add a notification destination (email, Slack webhook, PagerDuty)
5. Set schedule: **daily at 7:00 AM** (30 min after the monitoring job runs)

---

## Step 9 — Schedule the daily workflow `[Platform Engineer]`

Deploy the Databricks Asset Bundle job from `dashboards/05_workflow_job.yaml`:

```bash
# Install Databricks CLI (one-time)
pip install databricks-cli

# Authenticate
databricks configure --token

# Deploy and run
databricks bundle deploy
databricks bundle run fraud_drift_monitoring
```

Or create the job manually in **Workflows → Create Job** using the task
configuration from the YAML file.

---

## Onboarding a new team `[Platform Engineer + Data Scientist]`

**Platform Engineer does:**

1. **Copy and adapt** `platform/02_create_inference_table.py` — change the column names
   to the new team's model inputs/outputs; run it once to create their table

2. **Edit `config.py`** (PLATFORM CONFIG section) and run `platform/01_setup_monitor.py` once:
   ```python
   CATALOG        = "irs_analytics"
   SCHEMA         = "compliance_monitoring"
   TABLE_NAME     = "compliance_score_log"
   BASELINE_TABLE = "compliance_baseline_q1"
   TIMESTAMP_COL  = "scored_at"
   PREDICTION_COL = "compliance_score"
   ```

3. **Grant** `SELECT` on `{catalog}.{schema}.{table_name}_profile_metrics` and
   `{table_name}_drift_metrics` to the data science team

**Data Scientist does:**

1. **Update `config.py`** (TEAM CONFIG section) with their feature lists and alert
   thresholds, then schedule `teams/fraud_detection/run_refresh_and_check.py` in Workflows

2. **Start writing predictions** to the inference table from their scoring pipeline

3. **Populate labels** (`is_fraud_actual` or equivalent) T+7 days after scoring

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: databricks.sdk` | SDK not installed | Add `%pip install databricks-sdk>=0.68.0` to first cell |
| `NameError: name 'spark' is not defined` | Running `.py` file outside Databricks | These files are Databricks notebooks — run them in the workspace, not locally |
| Monitor creates but drift table is empty | Baseline table has 0 rows | Run `teams/fraud_detection/01_load_sample_data.py` before creating the monitor |
| `RESOURCE_DOES_NOT_EXIST` on monitor create | Inference table doesn't exist yet | Run notebooks in order: 02 → 03 → 01 |
| All PSI values are NULL | Monitor ran before baseline table was populated | Re-run the refresh after the baseline table has data |
| Dashboard shows no data | Table names have wrong catalog prefix | Update dashboard queries to use your actual catalog name |

---

## Local development (no Databricks access needed)

The test suite lets you verify drift logic and dashboard SQL on your laptop:

```bash
# One-time setup
cd drift_monitoring
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt

# Run tests
pytest tests/ -v
```

What the tests verify:
- Stable synthetic data produces PSI < 0.10 on all features
- Drifted batch (V14 shifted +3σ, Amount scale doubled) produces PSI ≥ 0.20
- All 4 dashboard SQL files execute without errors on realistic data
- All 5 alert queries fire/don't-fire on the correct conditions

The tests use **DuckDB** to simulate the exact table schema that Databricks
Lakehouse Monitoring produces, so what passes locally will work in Databricks.
