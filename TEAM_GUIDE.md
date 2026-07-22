# Use-Case Data Scientist Guide

This guide covers everything your team needs to use the drift monitoring platform
that the platform team has already set up. You do not need to understand how the
infrastructure was built — only how to read and act on what it produces.

---

## What the Platform Team Has Already Done for You

Before you start, the platform team has:

1. Created a Unity Catalog schema and granted your team access
2. Registered a Lakehouse Monitoring monitor on your team's prediction table
3. Configured the monitor to use your prediction, label, and timestamp columns
4. Deployed dashboards and alert rules to Databricks SQL
5. Scheduled a daily job that triggers monitoring refreshes and sends alerts

**What you inherit:**

| What | Where in Databricks |
|---|---|
| Drift statistics table (auto-generated) | `irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics` |
| Profile statistics table (auto-generated) | `irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics` |
| Feature Drift dashboard | Databricks SQL → Dashboards |
| Model Performance dashboard | Databricks SQL → Dashboards |
| Data Quality dashboard | Databricks SQL → Dashboards |
| Alert notifications | Via email/Slack when thresholds are breached |

> **Your inference/scoring table is yours.** The platform team does not create it.
> Your team's scoring pipeline writes predictions to your existing table.
> The platform team registers a monitor *on top of* that table — reading it to produce
> the two metrics tables above. If your scoring table does not yet have the right columns
> for monitoring (timestamp, prediction score, optionally ground-truth label), the
> platform team can create a lightweight derived Delta table from it specifically for
> monitoring. See `PLATFORM_GUIDE.md → What Your Team Needs to Provide`.

---

## Your Team Configuration — Fill These In

The platform team set up the monitoring framework generically. Your team fills in
the use-case specific values. **All configuration lives in one place: `config.py`
at the repo root.** That is the only file you need to edit.

The platform engineer fills in the PLATFORM CONFIG section (catalog, schema, table
and column names) when onboarding your model. You fill in the TEAM CONFIG section
(which features to alert on, and your model's alert thresholds):

```python
# ── from config.py — TEAM CONFIG section ─────────────────────────────────────

# DATA DRIFT: which numeric features should trigger a PSI alert?
# Lakehouse Monitoring computes PSI + KS + Wasserstein for EVERY numeric column
# automatically — no configuration needed for that.
# List here only the columns that matter for your model.
# An alert on a low-signal feature is noise; an alert on a top predictor is actionable.
CRITICAL_NUMERIC_FEATURES = [
    "V14",      # top fraud signal feature — replace with your important features
    "V17",
    "V12",
    "V10",
    "Amount",
]

# DATA DRIFT: which categorical features should trigger a chi-squared alert?
# Lakehouse Monitoring computes chi-squared + TV + JS for EVERY string column.
# List here only the categorical columns you want to alert on.
CRITICAL_CATEGORICAL_FEATURES = [
    "fraud_decision",   # replace with your important categorical features
]

# CONCEPT DRIFT: alert if current-week AUC falls below this value
# Set to: your baseline AUC minus your tolerated drop (e.g. 0.95 baseline - 0.04 = 0.91)
AUC_ALERT_BELOW   = 0.88

# CONCEPT DRIFT: alert if recall drops more than this many percentage points window-over-window
RECALL_DROP_ALERT = 0.05

# PSI severity thresholds — Databricks documented values; change only if you have a reason.
PSI_MODERATE    = 0.10   # 0.10–0.20: moderate shift, watch the trend
PSI_SIGNIFICANT = 0.20   # >= 0.20: significant shift, alert fires
```

**What Lakehouse Monitoring computes automatically — without any configuration from you:**
- PSI, KS test, and Wasserstein distance for every numeric column in your table
- Chi-squared test, Total Variation, and Jensen-Shannon distance for every string column
- AUC, F1, precision, recall, and log loss for every time window where your label column is populated

**What your team configures:**
- Which columns are important enough to trigger an alert (your domain knowledge)
- Your AUC alert threshold (based on your baseline model performance)
- The table and column names that match your scoring pipeline's schema

---

## Your Inference Table — What Lakehouse Monitoring Needs

For Lakehouse Monitoring to work on your scoring table, it needs at minimum:

| Column | Type | Purpose |
|---|---|---|
| A timestamp column | `TIMESTAMP` | Defines daily/weekly time windows |
| A prediction column | `DOUBLE` or `STRING` | The model's output score |
| A label column *(optional)* | `INT` or `STRING` | Ground truth — enables AUC/recall/precision metrics |
| A model version column *(optional)* | `STRING` | Enables per-version performance comparison |

**All other columns in your table** (your input features) are automatically included in
data drift monitoring — Lakehouse Monitoring computes drift statistics on every numeric
and categorical column it finds. You do not need to list them anywhere.

**If your scoring table's schema does not fit this structure** (e.g., it uses different
column types, or ground-truth labels are in a separate table), the platform team can
create a monitoring-specific Delta table that joins and reshapes your data. Tell the
platform team what you have and they will adapt the registration.

**Ground truth labels:** Populate your label column T+7 days after each prediction is
made, once cases have been resolved. Concept drift metrics (AUC, recall, precision) are
only computed for rows where the label column is not null. If you never populate it, you
still get all data drift metrics — but not performance metrics.

---

## What Lakehouse Monitoring Computes for You

After the platform team registers a monitor and the daily refresh runs, Databricks
automatically writes statistics to two output tables. You never create these — you
only query them.

### Monitoring refresh

A "Lakehouse Monitoring refresh" is the process where Databricks:
- Reads your inference/scoring table
- Groups rows into time windows (daily and weekly)
- Computes all statistical tests for **every** numeric and categorical column automatically
- Computes model performance metrics (AUC, recall, etc.) for rows where your label column is not null
- Writes results to `{your_table}_drift_metrics` and `{your_table}_profile_metrics`
- Updates the dashboards

It runs automatically each night (configured by the platform team). You can also
trigger it manually: **Catalog → your table → Data Quality tab → Refresh now**.

### `{your_table}_drift_metrics` — data drift

One row per column per time window. Contains statistical test results comparing
the current window against your baseline table.

- **Numeric columns** (e.g. your model input features, prediction score):
  PSI, KS test statistic + p-value, Wasserstein distance
- **Categorical columns** (e.g. model version, decision label):
  Chi-squared test statistic + p-value, Total Variation, Jensen-Shannon, L-infinity

Databricks computes these for **all** columns in your table — no per-column
configuration is needed. Your team's job is to decide which of these results
are worth alerting on (done in the TEAM CONFIG section of `config.py`).

### `{your_table}_profile_metrics` — data quality + concept drift

One row per column per time window. Two types of rows:

**Feature profile rows** (for every column): mean, stddev, min, max, quantiles,
null count, null rate. Used for data quality monitoring — detecting null spikes,
volume drops, and distribution shifts via the profile rather than statistical tests.

**Accuracy metric rows** (when your label column is populated): rows where
`column_name` = metric name and `avg` = metric value. For example:

| `column_name` | What it measures |
|---|---|
| `roc_auc_score` | Discrimination ability (threshold-independent) |
| `f1_score` | Harmonic mean of precision and recall |
| `precision` | Of flagged positives, fraction that were real |
| `recall` | Of actual positives, fraction the model caught |
| `log_loss` | Calibration quality (lower = better) |

---

## Understanding the Statistics

### Data Drift Metrics (from `drift_metrics`)

#### PSI — Population Stability Index

**What it measures:** Overall shift in a numeric feature's distribution between the
current window and your baseline. A single number summarising how much the distribution
has changed.

**How to read it:**
- `PSI < 0.10` → Stable. Distribution is close to baseline.
- `0.10 ≤ PSI < 0.20` → Moderate shift. Watch the trend. Consider retraining soon.
- `PSI ≥ 0.20` → **Significant shift. Alert fires.** Investigate the feature.

**Limitation:** PSI does not tell you the *direction* of the shift — only its magnitude.
To understand which way the distribution moved (e.g. is Amount trending higher or lower?),
query `profile_metrics` for the mean and median trend on the same feature.

**Fraud context:** PSI ≥ 0.20 on `V14` or `V17` (the top fraud signal features)
indicates that fraud transaction patterns have changed significantly.
PSI ≥ 0.20 on `Amount` means the scale of transactions has shifted — investigate
whether this is a new fraud campaign pattern or a legitimate seasonal change.

---

#### KS Test — Kolmogorov-Smirnov Test

**What it measures:** Whether the current window's distribution and the baseline are
drawn from the same underlying distribution. Unlike PSI, it gives a formal p-value
with statistical confidence.

**How to read it:**
- `p-value > 0.05` → Cannot reject that distributions are the same. Stable.
- `p-value < 0.05` → Distributions differ significantly. Moderate concern.
- `p-value < 0.01` → Very strong evidence of a shift. High-priority.

**Use alongside PSI:** KS is more sensitive to differences in the middle of the
distribution; PSI is more sensitive to tail changes. A feature can trigger PSI
without KS (a tail shift) or KS without PSI (a subtle central shift). Use both.

---

#### Wasserstein Distance

**What it measures:** The "earth mover's distance" — how much probability mass must
be moved to transform the baseline distribution into the current one. Captures the
*size* of the shift, not just its presence.

**How to read it:** There is no universal threshold — interpret it relative to the
feature's own scale. A Wasserstein distance of 50 for `Amount` means the typical
transaction amount shifted by approximately $50. More useful for quantifying
*how much* the distribution moved than for triggering alerts.

---

#### Chi-Squared Test (categorical features)

**What it measures:** Whether the frequency distribution of a categorical feature
has changed. Applied automatically to string columns like `fraud_decision` and
`model_version`.

**How to read it:**
- `p-value > 0.05` → Category mix is stable.
- `p-value < 0.05` → Category frequencies have shifted.

**Fraud context:** A shift in `fraud_decision` distribution means the model is
flagging transactions at a different rate than baseline — either fraud volume has
changed or the model's threshold behaviour has shifted.

---

#### Total Variation (TV) and Jensen-Shannon (JS) Distance

**What they measure:** Both apply to categorical features and give an alternative
to chi-squared for large samples (where chi-squared almost always rejects at p<0.05).

**How to read TV:**
- `TV = 0` → Distributions are identical.
- `TV = 1` → Distributions are completely non-overlapping.
- `TV > 0.2` → Strong signal of a categorical distribution shift.
  TV is always in [0, 1], making it easy to compare across features.

**How to read JS:**
- `JS ≈ 0` → Distributions are nearly identical.
- `JS ≈ 1` → Distributions are completely different.
  JS is symmetric and bounded between 0 and 1.

**When to use them:** On large datasets (tens of thousands of rows), chi-squared
p-values are nearly always < 0.05 even for trivial differences. TV and JS give
a *magnitude* reading that is more interpretable than a p-value in that setting.

---

### Concept Drift Metrics — Model Performance (from `profile_metrics`)

These are computed only when `is_fraud_actual` is populated (T+7 days). They measure
whether the model is still making accurate predictions, not just whether input
distributions have shifted.

#### ROC-AUC (Area Under the ROC Curve)

**What it measures:** The model's ability to rank fraud transactions above legitimate
ones, across all possible decision thresholds. AUC = 1.0 is perfect; AUC = 0.5 is
no better than random.

**Why it is the primary metric for fraud:** Fraud is extremely imbalanced (0.17%
fraud rate). Overall accuracy is meaningless — a model that predicts LEGITIMATE on
every transaction gets 99.83% accuracy. AUC measures *discrimination* regardless
of threshold, making it the right headline metric.

**Alert threshold:** AUC drop > 0.04 from baseline → investigate. Drop > 0.10 →
critical incident, retrain immediately.

**Leading indicator:** AUC degradation typically appears 1–2 weeks before the impact
shows up in business outcomes. Monitor the trend, not just the latest value.

---

#### Recall (Sensitivity)

**What it measures:** Of all actual fraud transactions in the window, what fraction
did the model correctly flag?

`Recall = True Positives / (True Positives + False Negatives)`

**Why it matters most for fraud:** Low recall means fraud is slipping through
undetected. Each missed fraud has a direct financial cost. In fraud detection,
**recall is typically more important than precision** — missing a fraud is worse
than a false alarm.

**Alert threshold:** Drop > 0.05 from baseline → operational alert.

**How to interpret a recall drop:**
- Recall drops while precision is stable → the model is missing a new fraud pattern
  it was not trained on (classic concept drift — fraudsters have adapted)
- Both recall and precision drop → broad model degradation, retraining required

---

#### Precision

**What it measures:** Of all transactions the model flagged as fraud, what fraction
were actually fraud?

`Precision = True Positives / (True Positives + False Positives)`

**Why it matters:** Low precision means too many legitimate transactions are flagged —
analyst fatigue, customer friction, operational cost.

**Alert threshold:** Drop > 0.05 from baseline.

**Precision vs recall tradeoff:**
- Recall drops, precision stable → model misses new fraud patterns
- Precision drops, recall stable → model too aggressive; threshold may need tuning
- Both drop → broad model degradation, full retraining required

---

#### F1 Score

**What it measures:** Harmonic mean of precision and recall.

`F1 = 2 × (Precision × Recall) / (Precision + Recall)`

**When to use it:** F1 is a single number that balances both false positives and
false negatives equally. For fraud, watch recall separately in addition to F1 —
the two can diverge in opposite directions.

---

#### Log Loss

**What it measures:** How well-calibrated the model's probability scores are.
A model that assigns `fraud_score = 0.95` to transactions that turn out to be
fraud 99% of the time is well-calibrated. Log loss penalises confident wrong
predictions heavily.

**Why it is a leading indicator:** Log loss often starts rising *before* AUC drops
because miscalibration typically precedes discrimination failure.

**How to read it:** Lower is better. Rising log loss with stable AUC means scores
are becoming unreliable as probabilities, but the model can still rank transactions.
Rising log loss *and* falling AUC means the model is both miscalibrated and less
discriminating — retrain.

---

#### Accuracy

**Why to ignore it for fraud:** With a 0.17% fraud rate, a model that predicts
LEGITIMATE on every transaction gets 99.83% accuracy. Accuracy is shown for
completeness but should not drive monitoring decisions. Use AUC and recall instead.

---

## The Four Dashboards

The platform team has deployed these dashboards to Databricks SQL. You consume them.

### Dashboard 1 — Feature Drift Overview
**Review:** Daily, after the overnight monitoring refresh.

| Widget | What it shows | Act when |
|---|---|---|
| PSI heatmap (30 days) | Color grid: feature × day, colored by PSI severity | Any red cell (PSI ≥ 0.20) |
| Top 10 drifted features | Bar chart: all features sorted by PSI with severity label | Top features in SIGNIFICANT band |
| PSI trend for critical features | 90-day line chart for the features you listed in `CRITICAL_NUMERIC_FEATURES` | Sustained upward trend even below 0.20 |
| Drift alert summary | Count tiles: STABLE / MODERATE / SIGNIFICANT | Any SIGNIFICANT count > 0 |
| Categorical chi-squared | All string features with chi-squared p-value | p-value < 0.05 on features in `CRITICAL_CATEGORICAL_FEATURES` |

**First thing to check:** The PSI heatmap — it shows the whole picture at a glance.
The heatmap covers all your features; the PSI trend focuses on the ones you care about most.

---

### Dashboard 2 — Model Performance (Concept Drift)
**Review:** Weekly.

| Widget | What it shows | Act when |
|---|---|---|
| Performance KPIs (latest week) | AUC, F1, precision, recall, log_loss | Any metric outside tolerance |
| AUC trend vs baseline | 180-day line chart with baseline reference line | AUC crosses below baseline − 0.04 |
| Precision / Recall / F1 weekly trend | Multi-line chart | Recall drops while precision stable |
| Score distribution PSI | PSI on fraud_score over time | PSI ≥ 0.20 on score column |
| Actual vs predicted fraud rate | Dual-axis: actual rate vs model flag rate | Widening gap between the two |
| Model version comparison | AUC/F1/precision/recall per model version | New version underperforms old |

**Most important view:** The AUC trend. A sustained downward slope before the alert
threshold is the time to act — not after the threshold is breached.

---

### Dashboard 3 — Data Quality Profile
**Review:** Daily. A data pipeline problem will corrupt all your drift metrics.

| Widget | What it shows | Act when |
|---|---|---|
| Null rate heatmap | % null per feature per day | Any feature > 5% null unexpectedly |
| Feature statistics summary | Mean, stddev, min, max, P25/P50/P75 | Values outside expected range |
| Null rate spikes | Features with sudden null increase > 5% | Immediately — pipeline issue |
| Transaction volume | Row count per day | Drop > 20% from 7-day average |
| Amount distribution trend | Mean, median, P95 of Amount | Sustained upward shift |
| Label coverage | % of rows with `is_fraud_actual` populated | Should reach 100% by T+7 |

**If you see a null spike or volume drop:** Do not act on drift metrics from that
window — they reflect incomplete or missing data. Fix the pipeline first.

---

### Dashboard 4 — Alert Rules (notifications)
These run as Databricks SQL Alerts on a schedule. You receive the notifications;
you do not need to manage the alert configuration.

| Alert | Trigger | What it means |
|---|---|---|
| PSI Breach | PSI ≥ 0.20 on V14, V17, V12, V10, or Amount | Fraud behavior has shifted significantly |
| AUC Drop | Weekly AUC < baseline − 0.04 | Model discrimination is degrading |
| Ingestion Gap | Zero rows in last 24h window | Data pipeline failure |
| Null Spike | Any numeric feature > 10% null | Upstream data quality problem |
| Score Distribution Shift | PSI ≥ 0.20 on fraud_score | Model output distribution has changed |

---

## Alert Response Playbook

### PSI Breach (data drift alert)

1. Open Dashboard 1 → PSI trend — sudden spike or gradual drift?
2. Open Dashboard 3 → Data quality — is the pipeline healthy?
3. If pipeline is healthy: is the drifted feature in your `CRITICAL_NUMERIC_FEATURES` list?
   - Yes → high priority → schedule retraining or investigate data source
   - No (a low-signal feature drifted) → monitor for 2 more weeks before acting
4. Query `profile_metrics` for mean/median on the drifted feature to understand
   the *direction* of the shift (PSI alone only tells you magnitude, not direction)

### AUC Drop (concept drift alert)

1. Open Dashboard 2 → Recall vs precision — which one dropped?
2. **Recall dropped, precision stable** → the model misses a new fraud pattern it
   was not trained on → retrain with labeled samples of the new pattern immediately
3. **Precision dropped, recall stable** → model over-flagging legitimate transactions
   → check if a threshold adjustment fixes it before retraining
4. **Both dropped** → broad degradation → full retraining required
5. Check Dashboard 1 → Does the AUC drop correlate with a PSI breach 2–4 weeks ago?
   (Data drift is a leading indicator; concept drift follows.)

### Ingestion Gap (data pipeline alert)

1. Check the Databricks workflow run logs for the affected date
2. Verify the scoring job completed
3. Do NOT use drift metrics from the gap window — they reflect incomplete data
4. Backfill the missing window after restoring the pipeline, then re-trigger a refresh

### Score Distribution Shift

This often precedes AUC degradation by 1–2 weeks. The model is still discriminating
but its calibration is changing.

1. Monitor AUC and recall closely for the next 2 weeks
2. Check if a new model version was recently deployed
3. Check if any upstream feature engineering changed

---

## Running Your Daily Notebook

`teams/fraud_detection/run_refresh_and_check.py` is your daily operational notebook.
It does four things:

1. Triggers a Lakehouse Monitoring refresh (waits for completion)
2. Queries `drift_metrics` for PSI breaches on critical features
3. Queries `profile_metrics` for AUC against `config.AUC_ALERT_BELOW`
4. Queries `profile_metrics` for recall drop against `config.RECALL_DROP_ALERT`

All thresholds and feature lists are read from `config.py` — no changes needed
inside the notebook itself. The platform team has scheduled this to run automatically.
You can also run it manually at any time from your Databricks workspace.

---

## Loading the Demo Dataset (fraud_detection team only)

`teams/fraud_detection/01_load_sample_data.py` loads the Kaggle Credit Card Fraud
dataset into the inference log table to demonstrate the platform with real data.

This notebook is specific to the fraud detection demo. In a production deployment,
your live scoring pipeline writes directly to the inference table and this notebook
is not needed.

**To load the demo data:**

1. Download the dataset: `kaggle datasets download -d mlg-ulb/creditcardfraud`
2. Upload `creditcard.csv` to the UC Volume at `/Volumes/irs_analytics/raw/datasets/`
3. Run `01_load_sample_data.py` on a Databricks cluster

See [`DATABRICKS_DEPLOYMENT.md`](DATABRICKS_DEPLOYMENT.md) for exact steps.

---

## Local Testing

The test suite verifies all drift logic and dashboard SQL on your laptop.
No Databricks cluster, no Spark, no real data required.

```bash
# One-time setup
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt

# Run all 33 tests
pytest tests/ -v
```

| Test file | Tests | What's verified |
|---|---|---|
| `test_drift_logic.py` | 8 | PSI thresholds, KS significance, stable vs drifted batches, chi-squared |
| `test_concept_drift.py` | 13 | AUC/recall drops, degradation summary, alert fires/silent, version comparison |
| `test_dashboard_sql.py` | 12 | All dashboard SQL queries execute; all 5 alert queries fire/stay silent correctly |

**How local tests relate to Databricks:**

- `drift_computer.py` computes PSI/KS/chi-squared/AUC/recall using the same
  algorithms Databricks uses, so you can validate thresholds without a cluster
- `db_builder.py` creates DuckDB tables with the exact schema that Lakehouse
  Monitoring auto-generates (`_profile_metrics` and `_drift_metrics`)
- Dashboard SQL is tested against those DuckDB tables — queries that pass locally
  will work correctly in Databricks

---

## Onboarding Your Team to a New Model

If your team trains a new model (e.g. v4.0) or adds a new use case, you need to:

1. **Tell the platform team:** your inference log table name, prediction column,
   label column, and timestamp column
2. **Start writing predictions** into the new inference table as soon as the model
   goes to production
3. **Populate labels** (`is_fraud_actual`) T+7 days after scoring, once cases resolve
4. **Update `config.py`** — change `TABLE_NAME` (and any column names that differ)
   to point to your new table. That single edit propagates to all notebooks automatically.

The platform team handles monitor registration and dashboard deployment.
You handle writing predictions, populating labels, and keeping `config.py` current.
