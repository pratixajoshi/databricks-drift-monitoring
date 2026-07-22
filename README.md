# Drift Monitoring Platform — IRS Analytics on Databricks E2

A production drift monitoring platform built on **Databricks Lakehouse Monitoring**
for the IRS analytical platform. Demonstrates end-to-end data drift and concept drift
monitoring using the Kaggle Credit Card Fraud Detection dataset as a reference example.

---

## Who Should Read What

This repository serves two distinct roles. Start with your guide — you do not need
to read the other one to do your job.

| I am a... | My guide | What I do |
|---|---|---|
| **Platform Engineer** | [`PLATFORM_GUIDE.md`](PLATFORM_GUIDE.md) | Set up shared infrastructure once; onboard teams |
| **Use-Case Data Scientist** | [`TEAM_GUIDE.md`](TEAM_GUIDE.md) | Consume the platform; monitor my model |

---

## Table of Contents (this file)

1. [What This Platform Does](#1-what-this-platform-does)
2. [Repository Structure](#2-repository-structure)
3. [Local Testing](#3-local-testing)

---

## 1. What This Platform Does

A machine learning model trained on historical data becomes less accurate over time.
Two distinct failure modes cause this silently:

| Failure mode | What changes | How this platform detects it |
|---|---|---|
| **Data drift** | Input feature distributions shift | PSI, KS test, chi-squared — per feature, per day |
| **Concept drift** | Feature → outcome relationship changes | AUC, F1, recall vs a known-good baseline |

Both are invisible without monitoring. A model can silently degrade for weeks before
it shows up in business outcomes (missed fraud, wrong compliance flags).

**The key design:** Databricks computes all statistics automatically on each monitoring
refresh. Teams write zero statistical code. The platform team registers a monitor once;
each team reads results from SQL dashboards.

**How Lakehouse Monitoring works (end to end):**

```
Your inference log table (one row per scored transaction)
  │
  ▼  Lakehouse Monitoring refresh (scheduled or triggered manually)
  │  Runs on Databricks — reads your table, computes all statistics.
  │  A "refresh" takes 5–15 min for ~280k rows.
  │
  ├─► {table}_profile_metrics    ← per-column descriptive stats per time window
  │     mean, stddev, quantiles, null rate, AUC, F1, recall, precision, log_loss
  │
  └─► {table}_drift_metrics      ← statistical test results per feature per window
        PSI, KS test, Wasserstein, chi-squared, TV, JS, L-infinity vs baseline
  │
  ▼  SQL dashboards query these two auto-generated tables
```

Databricks creates the two output tables automatically the first time a monitor is
registered. You never create them — you only query them.

---

## 2. Repository Structure

```
drift_monitoring/
│
├── PLATFORM_GUIDE.md              ← Platform engineer: read this first
├── TEAM_GUIDE.md                  ← Use-case data scientist: read this first
├── DATABRICKS_DEPLOYMENT.md       ← Step-by-step deployment (role-labeled)
│
├── config.py                      ← Single source of truth for ALL table names,
│                                     column names, and alert thresholds.
│                                     Platform engineer fills PLATFORM CONFIG;
│                                     data scientist fills TEAM CONFIG.
│
├── platform/                      ← Run once, by platform team
│   ├── 01_setup_monitor.py        Register Lakehouse Monitoring on a table
│   └── 02_create_inference_table.py  Create the inference log table schema
│
├── teams/
│   └── fraud_detection/           ← Fraud detection team's own notebooks
│       ├── 01_load_sample_data.py Load Kaggle dataset + simulate model scoring
│       └── run_refresh_and_check.py  Daily: refresh → check thresholds → alert
│
├── dashboards/
│   ├── 01_feature_drift_overview.sql   PSI heatmap, top drifted features
│   ├── 02_model_performance_drift.sql  AUC/F1/recall trend, version comparison
│   ├── 03_data_quality_profile.sql     Null rates, volume, distribution stats
│   ├── 04_alert_rules.sql              5 SQL Alert queries
│   └── 05_workflow_job.yaml            Databricks Asset Bundle: daily job
│
├── tests/                         ← Local tests — no Databricks required
│   ├── conftest.py
│   ├── data_generator.py
│   ├── drift_computer.py
│   ├── db_builder.py
│   ├── test_drift_logic.py         8 tests: data drift thresholds
│   ├── test_concept_drift.py       13 tests: AUC/recall drops, alerts
│   └── test_dashboard_sql.py       12 tests: all dashboard queries
│
├── .gitignore
├── requirements-local.txt         Test dependencies (pandas, scipy, duckdb, pytest)
└── requirements-databricks.txt    Cluster dependencies (databricks-sdk>=0.68.0)
```

---

## 3. Local Testing

The test suite verifies all drift logic and dashboard SQL on your laptop. No Spark,
no Databricks cluster, no real data required.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-local.txt
pytest tests/ -v
```

All 33 tests should pass. See [`TEAM_GUIDE.md`](TEAM_GUIDE.md#local-testing) for
what each test file verifies and how the DuckDB simulation relates to Databricks.

---

## FedRAMP Note

Databricks holds FedRAMP Moderate authorization on AWS (us-east-1, us-east-2, us-west-1,
us-west-2). Verify current Lakehouse Monitoring feature availability in your specific
FedRAMP workspace before deploying.
