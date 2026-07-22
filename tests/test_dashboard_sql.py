"""
Tests that all dashboard SQL queries execute without errors against the
local DuckDB tables.

Each test runs a query from the dashboards/ directory (adapted for DuckDB).
The goal is to catch schema mismatches, typos, and broken column references
BEFORE deploying to Databricks.

DuckDB differences from Databricks SQL:
  - No three-part catalog names; we use fraud_monitoring.table_name
  - struct<> columns are emulated as separate flat columns (ks_statistic, ks_pvalue etc.)
  - CURRENT_DATE works the same; date arithmetic uses INTERVAL syntax identically
"""

import pytest
import duckdb


def _q(conn: duckdb.DuckDBPyConnection, sql: str):
    """Run sql and return all rows. Fails the test on any error."""
    return conn.execute(sql).fetchall()


# ── Dashboard 1: Feature Drift Overview ──────────────────────────────────────

def test_d1_psi_heatmap(populated_db):
    rows = _q(populated_db, """
        SELECT
          window_start,
          column_name,
          ROUND(population_stability_index, 3) AS psi,
          CASE
            WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
            WHEN population_stability_index >= 0.10 THEN 'MODERATE'
            ELSE 'STABLE'
          END AS psi_severity
        FROM fraud_monitoring.fraud_predictions_drift_metrics
        WHERE drift_type  = 'BASELINE'
          AND granularity = '1 day'
        ORDER BY window_start DESC, psi DESC
    """)
    assert len(rows) > 0, "PSI heatmap returned no rows"


def test_d1_top10_drifted_features(populated_db):
    rows = _q(populated_db, """
        SELECT
          column_name,
          data_type,
          ROUND(population_stability_index, 4) AS psi,
          ROUND(ks_statistic, 4)               AS ks_stat,
          ROUND(ks_pvalue, 4)                  AS ks_pvalue
        FROM fraud_monitoring.fraud_predictions_drift_metrics
        WHERE drift_type  = 'BASELINE'
          AND granularity = '1 day'
          AND data_type   = 'DoubleType'
        ORDER BY psi DESC NULLS LAST
        LIMIT 10
    """)
    assert len(rows) == 10, f"Expected 10 rows, got {len(rows)}"


def test_d1_psi_trend_critical_features(populated_db):
    rows = _q(populated_db, """
        SELECT window_start, column_name,
               ROUND(population_stability_index, 4) AS psi
        FROM fraud_monitoring.fraud_predictions_drift_metrics
        WHERE drift_type  = 'BASELINE'
          AND granularity = '1 day'
          AND column_name IN ('V14', 'V17', 'V12', 'V10', 'Amount')
        ORDER BY window_start, column_name
    """)
    assert len(rows) > 0


def test_d1_drift_alert_summary(populated_db):
    rows = _q(populated_db, """
        SELECT
          CASE
            WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
            WHEN population_stability_index >= 0.10 THEN 'MODERATE'
            ELSE 'STABLE'
          END                          AS psi_severity,
          COUNT(DISTINCT column_name)  AS feature_count
        FROM fraud_monitoring.fraud_predictions_drift_metrics
        WHERE drift_type  = 'BASELINE'
          AND granularity = '1 day'
        GROUP BY psi_severity
    """)
    severities = {r[0] for r in rows}
    assert "SIGNIFICANT" in severities, (
        "Expected at least one SIGNIFICANT drift (drifted_df should have V14 PSI >= 0.20)"
    )


# ── Dashboard 2: Model Performance ───────────────────────────────────────────

def test_d2_performance_kpis(populated_db):
    rows = _q(populated_db, """
        SELECT column_name, ROUND(avg, 4) AS metric_value, window_start
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE granularity = '1 week'
          AND column_name IN ('fraud_score', 'Amount')
        ORDER BY column_name
    """)
    assert len(rows) > 0


def test_d2_fraud_rate_over_time(populated_db):
    rows = _q(populated_db, """
        SELECT
          DATE_TRUNC('week', transaction_ts)              AS week,
          COUNT(*)                                        AS total_transactions,
          SUM(is_fraud_actual)                            AS actual_fraud_count,
          ROUND(SUM(is_fraud_actual)::double / COUNT(*), 5) AS actual_fraud_rate,
          ROUND(AVG(fraud_score), 4)                      AS avg_fraud_score
        FROM fraud_monitoring.fraud_predictions
        GROUP BY DATE_TRUNC('week', transaction_ts)
        ORDER BY week
    """)
    assert len(rows) > 0


# ── Dashboard 3: Data Quality ─────────────────────────────────────────────────

def test_d3_null_rate_heatmap(populated_db):
    rows = _q(populated_db, """
        SELECT window_start, column_name,
               ROUND(percent_null * 100, 2) AS pct_null, count
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE granularity = '1 day'
          AND data_type = 'DoubleType'
        ORDER BY window_start DESC, pct_null DESC
    """)
    assert len(rows) > 0


def test_d3_feature_stats_summary(populated_db):
    rows = _q(populated_db, """
        SELECT column_name, data_type,
               ROUND(avg, 4) AS mean, ROUND(stddev, 4) AS std_dev,
               ROUND(min, 4) AS minimum, ROUND(max, 4) AS maximum,
               ROUND(percent_null * 100, 2) AS pct_null,
               ROUND(p25, 4), ROUND(p50, 4), ROUND(p75, 4)
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE granularity = '1 day'
          AND data_type = 'DoubleType'
        ORDER BY column_name
    """)
    col_names = {r[0] for r in rows}
    assert "V14" in col_names
    assert "Amount" in col_names


def test_d3_transaction_volume(populated_db):
    rows = _q(populated_db, """
        SELECT window_start, MAX(count) AS row_count
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE granularity = '1 day' AND column_name = 'Amount'
        GROUP BY window_start
        ORDER BY window_start
    """)
    assert len(rows) > 0


# ── Dashboard 4: Alert Rules ──────────────────────────────────────────────────

def test_alert1_psi_breach_fires_for_drifted_data(populated_db):
    """Alert 1 should fire: drifted batch has V14 PSI >= 0.20."""
    rows = _q(populated_db, """
        SELECT column_name, ROUND(population_stability_index, 4) AS psi
        FROM fraud_monitoring.fraud_predictions_drift_metrics
        WHERE drift_type  = 'BASELINE'
          AND granularity = '1 day'
          AND window_start = '2024-07-01'
          AND population_stability_index >= 0.20
          AND column_name IN ('V14', 'V17', 'V12', 'V10', 'Amount')
    """)
    assert len(rows) > 0, (
        "Alert 1 should fire — V14 and Amount have significant drift in drifted_df"
    )


def test_alert1_psi_breach_silent_for_stable_data(populated_db):
    """Alert 1 should NOT fire for the stable current window."""
    rows = _q(populated_db, """
        SELECT column_name, ROUND(population_stability_index, 4) AS psi
        FROM fraud_monitoring.fraud_predictions_drift_metrics
        WHERE drift_type  = 'BASELINE'
          AND granularity = '1 day'
          AND window_start = '2024-04-01'
          AND population_stability_index >= 0.20
          AND column_name IN ('V14', 'V17', 'V12', 'V10', 'Amount')
    """)
    assert len(rows) == 0, (
        f"Alert 1 should be silent for stable data, but fired for: {rows}"
    )


def test_alert4_null_spike_query_runs(populated_db):
    """Alert 4 (null spike) query runs without error."""
    rows = _q(populated_db, """
        SELECT column_name, ROUND(percent_null * 100, 2) AS pct_null,
               window_start, 'NULL_SPIKE' AS alert_type
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE granularity = '1 day'
          AND percent_null > 0.10
          AND data_type = 'DoubleType'
    """)
    # No nulls injected in synthetic data → should return 0 rows
    assert isinstance(rows, list)
