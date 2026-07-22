-- ============================================================
-- DASHBOARD 3: Data Quality Profile
-- Databricks SQL
--
-- DATA SOURCE: fraud_predictions_profile_metrics
-- AUDIENCE:    Data engineers, platform team, QA
--
-- Shows: null rates, distribution statistics, outliers,
--        feature value ranges over time.
-- ============================================================


-- ── Widget 1: Null Rate Heatmap — all features, last 30 days ─────────────────
-- Visualization: Heatmap  |  X=window_date  Y=column_name  Color=pct_null
SELECT
  DATE(window.start)            AS window_date,
  column_name,
  ROUND(percent_null * 100, 2)  AS pct_null,
  count                         AS row_count
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity    = '1 day'
  AND window.start  >= CURRENT_DATE - INTERVAL 30 DAYS
  AND column_name NOT IN ('transaction_id', 'scored_by', 'ingested_ts')
  AND data_type IN ('DoubleType', 'IntegerType', 'LongType')
ORDER BY window_date DESC, pct_null DESC;


-- ── Widget 2: Feature Statistics Summary (latest snapshot) ───────────────────
-- Visualization: Table  |  One row per feature with descriptive stats
SELECT
  column_name,
  data_type,
  ROUND(avg, 4)                 AS mean,
  ROUND(stddev, 4)              AS std_dev,
  ROUND(min, 4)                 AS minimum,
  ROUND(max, 4)                 AS maximum,
  ROUND(percent_null * 100, 2)  AS pct_null,
  ROUND(percent_zeros * 100, 2) AS pct_zero,
  -- quantiles is an array of 1000 percentile values; extract P25/P50/P75
  ROUND(quantiles[249], 4)      AS p25,
  ROUND(quantiles[499], 4)      AS p50_median,
  ROUND(quantiles[749], 4)      AS p75
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 day'
  AND window.end  = (
      SELECT MAX(window.end)
      FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
      WHERE granularity = '1 day'
  )
  AND data_type IN ('DoubleType', 'FloatType', 'IntegerType', 'LongType')
ORDER BY column_name;


-- ── Widget 3: Anomalous Null Spikes (sudden increase > 5%) ───────────────────
-- Visualization: Table with red-badge conditional formatting on null_spike_pct
WITH daily_nulls AS (
  SELECT
    column_name,
    DATE(window.start)                           AS window_date,
    ROUND(percent_null * 100, 2)                 AS pct_null,
    LAG(ROUND(percent_null * 100, 2)) OVER (
      PARTITION BY column_name
      ORDER BY window.start
    )                                            AS prev_pct_null
  FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
  WHERE granularity = '1 day'
    AND window.start >= CURRENT_DATE - INTERVAL 30 DAYS
)
SELECT
  column_name,
  window_date,
  prev_pct_null,
  pct_null                                       AS current_pct_null,
  ROUND(pct_null - prev_pct_null, 2)             AS null_spike_pct
FROM daily_nulls
WHERE pct_null - prev_pct_null > 5.0            -- alert on > 5% spike in nulls
ORDER BY null_spike_pct DESC;


-- ── Widget 4: Transaction Volume Over Time (row count monitoring) ─────────────
-- Visualization: Bar chart  |  Detects ingestion gaps or data pipeline failures
SELECT
  DATE(window.start)   AS window_date,
  MAX(count)           AS row_count,
  -- Flag days where volume drops > 20% from 7-day rolling average
  AVG(MAX(count)) OVER (
    ORDER BY DATE(window.start)
    ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING
  )                    AS rolling_7d_avg
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity   = '1 day'
  AND column_name   = 'Amount'   -- use any numeric column; row count is the same for all
  AND window.start >= CURRENT_DATE - INTERVAL 90 DAYS
GROUP BY DATE(window.start)
ORDER BY window_date;


-- ── Widget 5: Amount Distribution Stats Over Time ────────────────────────────
-- Visualization: Line chart  |  Shows if transaction amount distribution is shifting
-- This is also a leading indicator of fraud campaign changes
SELECT
  DATE(window.start)        AS window_date,
  ROUND(avg, 2)             AS mean_amount,
  ROUND(stddev, 2)          AS std_amount,
  ROUND(quantiles[499], 2)  AS median_amount,
  ROUND(quantiles[949], 2)  AS p95_amount,
  ROUND(max, 2)             AS max_amount
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 day'
  AND column_name = 'Amount'
  AND window.start >= CURRENT_DATE - INTERVAL 180 DAYS
ORDER BY window_date;


-- ── Widget 6: Ground Truth Label Coverage (data pipeline health) ──────────────
-- Visualization: Line chart  |  Tracks T+7 label backfill completion rate
SELECT
  DATE(window.start)                    AS window_date,
  ROUND((1 - percent_null) * 100, 1)   AS label_coverage_pct,
  count                                 AS scored_rows,
  ROUND(count * (1 - percent_null))     AS labeled_rows
FROM irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
WHERE granularity = '1 day'
  AND column_name = 'is_fraud_actual'
  AND window.start >= CURRENT_DATE - INTERVAL 60 DAYS
ORDER BY window_date;
