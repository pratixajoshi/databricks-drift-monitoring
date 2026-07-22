-- ============================================================
-- DASHBOARD 4: Databricks SQL Alert Rules
--
-- These are saved as Databricks SQL Alerts (not dashboard widgets).
-- Each query returns rows ONLY when the alert condition is met.
-- Set each alert to notify via email or Slack webhook.
--
-- HOW TO USE:
--   1. Open Databricks SQL → Alerts → New Alert
--   2. Paste each query
--   3. Set: "Alert when query returns > 0 rows"
--   4. Set notification destination (email / Slack / webhook)
--   5. Schedule: run 30 min after Lakehouse Monitoring refresh completes
-- ============================================================


-- ── Alert 1: Critical feature PSI breach ─────────────────────────────────────
-- FIRES WHEN: Any of the top 5 fraud signal features has PSI >= 0.20 today
SELECT
  column_name,
  ROUND(population_stability_index, 4)  AS psi,
  DATE(window.start)                    AS window_date,
  'PSI_BREACH'                          AS alert_type
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND window.end  = (
      SELECT MAX(window.end) FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
      WHERE granularity = '1 day'
  )
  AND population_stability_index >= 0.20
  AND column_name IN ('V14', 'V17', 'V12', 'V10', 'Amount');


-- ── Alert 2: Model AUC drops more than 4 points from baseline ────────────────
-- FIRES WHEN: Weekly AUC falls below 0.88 (baseline 0.92 minus 0.04 tolerance)
SELECT
  DATE(window.start)    AS week_start,
  ROUND(avg, 4)         AS roc_auc,
  ROUND(avg - 0.92, 4)  AS delta_from_baseline,
  'AUC_DROP'            AS alert_type
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 week'
  AND column_name = 'roc_auc_score'
  AND window.end  = (
      SELECT MAX(window.end) FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
      WHERE granularity = '1 week'
  )
  AND avg < 0.88;


-- ── Alert 3: Ingestion gap — no new data in 24 hours ─────────────────────────
-- FIRES WHEN: Row count for latest day is zero or the day is missing entirely
SELECT
  'NO_DATA'                             AS alert_type,
  CURRENT_DATE                          AS expected_date,
  COALESCE(MAX(count), 0)               AS actual_row_count
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 day'
  AND DATE(window.start) = CURRENT_DATE - INTERVAL 1 DAY
  AND column_name = 'Amount'
HAVING COALESCE(MAX(count), 0) = 0;


-- ── Alert 4: Null rate spike on any feature > 10% ────────────────────────────
-- FIRES WHEN: Any feature suddenly has > 10% nulls (data pipeline issue)
SELECT
  column_name,
  ROUND(percent_null * 100, 2)  AS pct_null,
  DATE(window.start)            AS window_date,
  'NULL_SPIKE'                  AS alert_type
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 day'
  AND window.end  = (
      SELECT MAX(window.end) FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
      WHERE granularity = '1 day'
  )
  AND percent_null > 0.10
  AND column_name NOT IN ('is_fraud_actual')   -- label nulls are expected pre-T+7
  AND data_type IN ('DoubleType', 'FloatType');


-- ── Alert 5: Score distribution shifts significantly (fraud campaign change) ──
-- FIRES WHEN: PSI on fraud_score column crosses 0.20
-- This often precedes AUC degradation and signals a new fraud pattern
SELECT
  ROUND(population_stability_index, 4)  AS score_psi,
  ROUND(wasserstein_distance, 4)        AS wasserstein,
  DATE(window.start)                    AS window_date,
  'SCORE_DISTRIBUTION_SHIFT'            AS alert_type
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND column_name = 'fraud_score'
  AND window.end  = (
      SELECT MAX(window.end) FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
      WHERE granularity = '1 day'
  )
  AND population_stability_index >= 0.20;
