-- ============================================================
-- DASHBOARD 2: Model Performance (Concept Drift)
-- Databricks SQL — InferenceLog monitor output
--
-- DATA SOURCE: fraud_predictions_profile_metrics
--             fraud_predictions_drift_metrics
-- AUDIENCE:   ML engineers, model risk team, operations
--
-- NOTE: Accuracy metrics (roc_auc, f1, precision, recall) appear
--       in profile_metrics when label_col (is_fraud_actual) is set
--       and ground truth has been populated. They are aggregated
--       per time window by the InferenceLog monitor.
-- ============================================================


-- ── Widget 1: Model Performance KPIs — latest week ───────────────────────────
-- Visualization: Counter tiles (one per metric)
--
-- InferenceLog monitors write accuracy metrics into profile_metrics.
-- The column_name for these rows is the model metric name itself.
SELECT
  column_name                           AS metric,
  ROUND(avg, 4)                         AS metric_value,
  window.start                          AS window_start,
  window.end                            AS window_end
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 week'
  AND column_name IN (
      'accuracy_score', 'roc_auc_score', 'f1_score',
      'precision', 'recall', 'log_loss'
  )
  AND window.end = (
      SELECT MAX(window.end)
      FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
      WHERE granularity = '1 week'
  )
ORDER BY column_name;


-- ── Widget 2: AUC Trend over Time (concept drift signal) ─────────────────────
-- Visualization: Line chart  |  X=week  Y=roc_auc  Reference line at 0.92 (baseline)
SELECT
  DATE(window.start)    AS week_start,
  ROUND(avg, 4)         AS roc_auc,
  0.92                  AS baseline_auc,        -- Q1 2024 baseline value
  ROUND(avg - 0.92, 4)  AS delta_from_baseline
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 week'
  AND column_name = 'roc_auc_score'
  AND window.start >= CURRENT_DATE - INTERVAL 180 DAYS
ORDER BY week_start;


-- ── Widget 3: Precision / Recall / F1 — weekly trend ─────────────────────────
-- Visualization: Multi-line chart  |  X=week  Y=score  Series=metric
SELECT
  DATE(window.start)   AS week_start,
  column_name          AS metric,
  ROUND(avg, 4)        AS score
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity  = '1 week'
  AND column_name IN ('precision', 'recall', 'f1_score')
  AND window.start >= CURRENT_DATE - INTERVAL 90 DAYS
ORDER BY week_start, column_name;


-- ── Widget 4: Prediction Score Distribution Shift ────────────────────────────
-- Visualization: Table with sparkline  |  Shows score distribution over time
-- PSI on the fraud_score column tells us if model output distribution shifted
SELECT
  DATE(window.start)                    AS window_date,
  ROUND(population_stability_index, 4)  AS score_psi,
  ROUND(ks_test.statistic, 4)           AS ks_stat,
  ROUND(ks_test.pvalue, 4)              AS ks_pvalue,
  ROUND(wasserstein_distance, 4)        AS wasserstein,
  CASE
    WHEN population_stability_index >= 0.20 THEN 'Score distribution SIGNIFICANTLY shifted'
    WHEN population_stability_index >= 0.10 THEN 'Score distribution moderately shifted'
    ELSE 'Score distribution stable'
  END                                   AS interpretation
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND column_name = 'fraud_score'
  AND window.start >= CURRENT_DATE - INTERVAL 90 DAYS
ORDER BY window_date DESC;


-- ── Widget 5: Fraud Rate vs Model Threshold Over Time ────────────────────────
-- Visualization: Dual-axis line chart  |  Left=actual_fraud_rate  Right=model_fraud_rate
-- This is a JOIN between profile_metrics (actual) and inference log (predicted)
SELECT
  DATE_TRUNC('week', transaction_ts)    AS week,
  COUNT(*)                              AS total_transactions,
  SUM(is_fraud_actual)                  AS actual_fraud_count,
  ROUND(SUM(is_fraud_actual) / COUNT(*), 5)  AS actual_fraud_rate,
  SUM(CASE WHEN fraud_decision = 'FRAUD' THEN 1 ELSE 0 END) AS predicted_fraud_count,
  ROUND(
    SUM(CASE WHEN fraud_decision = 'FRAUD' THEN 1 ELSE 0 END) / COUNT(*), 5
  )                                     AS predicted_fraud_rate,
  ROUND(AVG(fraud_score), 4)            AS avg_fraud_score
FROM irs_analytics.fraud_monitoring.fraud_predictions
WHERE transaction_ts >= CURRENT_DATE - INTERVAL 180 DAYS
  AND is_fraud_actual IS NOT NULL
GROUP BY DATE_TRUNC('week', transaction_ts)
ORDER BY week;


-- ── Widget 6: Model Version Comparison (slice by model_id_col) ───────────────
-- Visualization: Grouped bar chart  |  X=model_version  Y=metric  Group=metric_name
-- InferenceLog auto-slices by model_id_col so each version gets its own metrics row
SELECT
  model_id_col                          AS model_version,
  column_name                           AS metric,
  ROUND(avg, 4)                         AS score,
  DATE(window.start)                    AS week_start
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 week'
  AND column_name IN ('roc_auc_score', 'f1_score', 'precision', 'recall')
  AND window.end = (
      SELECT MAX(window.end)
      FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
      WHERE granularity = '1 week'
  )
ORDER BY model_version, metric;
