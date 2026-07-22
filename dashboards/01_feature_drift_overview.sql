-- ============================================================
-- DASHBOARD 1: Feature Drift Overview (Data Drift)
-- Databricks SQL — paste each query into a separate widget
--
-- DATA SOURCE: fraud_predictions_drift_metrics
-- REFRESH:     Scheduled daily after Lakehouse Monitoring refresh
-- AUDIENCE:    Data scientists, ML engineers, platform team
-- ============================================================


-- ── Widget 1: PSI Heat Map — all features, last 30 days ──────────────────────
-- Visualization: Heatmap  |  X=window_start  Y=column_name  Color=psi_severity
SELECT
  DATE(window.start)              AS window_date,
  column_name,
  ROUND(population_stability_index, 3) AS psi,
  CASE
    WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
    WHEN population_stability_index >= 0.10 THEN 'MODERATE'
    ELSE 'STABLE'
  END                             AS psi_severity,
  -- Numeric rank so heatmap can color-code
  CASE
    WHEN population_stability_index >= 0.20 THEN 3
    WHEN population_stability_index >= 0.10 THEN 2
    ELSE 1
  END                             AS severity_rank
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type     = 'BASELINE'
  AND granularity    = '1 day'
  AND window.start  >= CURRENT_DATE - INTERVAL 30 DAYS
  AND column_name NOT IN ('transaction_id', 'ingested_ts', 'scored_by')
ORDER BY window_date DESC, psi DESC;


-- ── Widget 2: Top 10 Most Drifted Features (latest window) ───────────────────
-- Visualization: Horizontal bar chart  |  Y=column_name  X=psi  Color=psi_severity
SELECT
  column_name,
  data_type,
  ROUND(population_stability_index, 4)  AS psi,
  ROUND(ks_test.statistic, 4)           AS ks_statistic,
  ROUND(ks_test.pvalue, 4)              AS ks_pvalue,
  ROUND(wasserstein_distance, 4)        AS wasserstein,
  CASE
    WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
    WHEN population_stability_index >= 0.10 THEN 'MODERATE'
    ELSE 'STABLE'
  END                                   AS psi_severity
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND window.end  = (
      SELECT MAX(window.end)
      FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
      WHERE granularity = '1 day'
  )
  AND data_type IN ('DoubleType', 'FloatType', 'LongType', 'IntegerType')
ORDER BY psi DESC NULLS LAST
LIMIT 10;


-- ── Widget 3: PSI Trend for the 5 Most Important Features (time series) ──────
-- Visualization: Line chart  |  X=window_date  Y=psi  Series=column_name
SELECT
  DATE(window.start)                    AS window_date,
  column_name,
  ROUND(population_stability_index, 4)  AS psi
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND column_name IN ('V14', 'V17', 'V12', 'V10', 'Amount')  -- top fraud signal features
  AND window.start >= CURRENT_DATE - INTERVAL 90 DAYS
ORDER BY window_date, column_name;


-- ── Widget 4: Drift Alert Summary — counts by severity (last 7 days) ─────────
-- Visualization: Counter tiles  |  3 tiles: STABLE / MODERATE / SIGNIFICANT
SELECT
  CASE
    WHEN population_stability_index >= 0.20 THEN 'SIGNIFICANT'
    WHEN population_stability_index >= 0.10 THEN 'MODERATE'
    ELSE 'STABLE'
  END                AS psi_severity,
  COUNT(DISTINCT column_name) AS feature_count
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND window.start >= CURRENT_DATE - INTERVAL 7 DAYS
GROUP BY psi_severity
ORDER BY feature_count DESC;


-- ── Widget 5: Categorical features — Chi-squared p-value heatmap ─────────────
-- Visualization: Table with conditional formatting  |  p < 0.05 = red
SELECT
  DATE(window.start)                    AS window_date,
  column_name,
  ROUND(chi_squared_test.statistic, 4)  AS chi2_statistic,
  ROUND(chi_squared_test.pvalue, 4)     AS chi2_pvalue,
  ROUND(tv_distance, 4)                 AS total_variation,
  ROUND(js_distance, 4)                 AS jensen_shannon,
  CASE
    WHEN chi_squared_test.pvalue < 0.01 THEN 'HIGH (p<0.01)'
    WHEN chi_squared_test.pvalue < 0.05 THEN 'MODERATE (p<0.05)'
    ELSE 'STABLE'
  END                                   AS drift_signal
FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
WHERE drift_type  = 'BASELINE'
  AND granularity = '1 day'
  AND data_type   = 'StringType'
  AND window.end  = (
      SELECT MAX(window.end)
      FROM irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics
      WHERE granularity = '1 day'
  )
ORDER BY chi_squared_test.pvalue ASC NULLS LAST;
