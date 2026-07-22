"""
Builds DuckDB tables that mirror the exact schema Databricks Lakehouse Monitoring
produces after a refresh.

Table names match the dashboard SQL queries exactly:
  irs_analytics.fraud_monitoring.fraud_predictions           (inference log)
  irs_analytics.fraud_monitoring.fraud_predictions_profile_metrics
  irs_analytics.fraud_monitoring.fraud_predictions_drift_metrics

DuckDB doesn't have three-part catalog names, so we use schemas as namespaces:
  fraud_monitoring.fraud_predictions
  fraud_monitoring.fraud_predictions_profile_metrics
  fraud_monitoring.fraud_predictions_drift_metrics
"""

import pandas as pd
import numpy as np
import duckdb
from datetime import date
from tests.drift_computer import run_drift_scan, compute_psi, compute_model_performance
from scipy import stats


NUMERIC_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount", "fraud_score"]
CATEGORICAL_COLS = ["fraud_decision", "model_version"]

# Accuracy metric names — Databricks writes these as rows in profile_metrics
# where column_name = the metric name and avg = the metric value.
ACCURACY_METRICS = [
    "roc_auc_score", "f1_score", "precision", "recall", "log_loss", "accuracy_score"
]


def build_tables(
    conn: duckdb.DuckDBPyConnection,
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    drifted_df: pd.DataFrame,
    stable_perf_df: pd.DataFrame = None,
    degraded_perf_df: pd.DataFrame = None,
) -> None:
    conn.execute("CREATE SCHEMA IF NOT EXISTS fraud_monitoring")

    _create_inference_log(conn, baseline_df, current_df, drifted_df)
    _create_profile_metrics(conn, baseline_df, current_df, drifted_df,
                            stable_perf_df, degraded_perf_df)
    _create_drift_metrics(conn, baseline_df, current_df, drifted_df)


def _create_inference_log(conn, baseline_df, current_df, drifted_df):
    all_rows = pd.concat([baseline_df, current_df, drifted_df], ignore_index=True)
    conn.execute("DROP TABLE IF EXISTS fraud_monitoring.fraud_predictions")
    conn.execute("""
        CREATE TABLE fraud_monitoring.fraud_predictions AS
        SELECT * FROM all_rows
    """)


def _make_profile_row(df: pd.DataFrame, col: str, window_start: date,
                      window_end: date, granularity: str) -> dict:
    s = df[col].dropna()
    quantiles = np.quantile(s, np.linspace(0, 1, 1000)).tolist() if pd.api.types.is_numeric_dtype(s) else None
    return {
        "window_start":    window_start,
        "window_end":      window_end,
        "granularity":     granularity,
        "column_name":     col,
        "data_type":       "DoubleType" if pd.api.types.is_numeric_dtype(s) else "StringType",
        "count":           len(df),
        "num_nulls":       int(df[col].isna().sum()),
        "percent_null":    round(df[col].isna().mean(), 6),
        "avg":             round(float(s.mean()), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "stddev":          round(float(s.std()), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "min":             round(float(s.min()), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "max":             round(float(s.max()), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "median":          round(float(s.median()), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "percent_zeros":   round((s == 0).mean(), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "distinct_count":  int(s.nunique()),
        "p25":             round(float(np.percentile(s, 25)), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "p50":             round(float(np.percentile(s, 50)), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "p75":             round(float(np.percentile(s, 75)), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "p95":             round(float(np.percentile(s, 95)), 6) if pd.api.types.is_numeric_dtype(s) else None,
        "model_id_col":    None,
        "log_type":        "INPUT",
        "monitor_version": 1,
    }


def _make_accuracy_row(metric_name: str, metric_value: float,
                        window_start: date, window_end: date,
                        granularity: str, model_version: str) -> dict:
    """
    Databricks InferenceLog monitors write accuracy metrics as profile_metrics rows
    where column_name = metric name (e.g. 'roc_auc_score') and avg = the metric value.
    All other stats fields are null for these rows.
    """
    return {
        "window_start":    window_start,
        "window_end":      window_end,
        "granularity":     granularity,
        "column_name":     metric_name,
        "data_type":       "MetricType",
        "count":           None,
        "num_nulls":       None,
        "percent_null":    None,
        "avg":             round(metric_value, 6),
        "stddev":          None,
        "min":             None,
        "max":             None,
        "median":          None,
        "percent_zeros":   None,
        "distinct_count":  None,
        "p25":             None,
        "p50":             None,
        "p75":             None,
        "p95":             None,
        "model_id_col":    model_version,
        "log_type":        "SCORED",
        "monitor_version": 1,
    }


def _create_profile_metrics(conn, baseline_df, current_df, drifted_df,
                             stable_perf_df=None, degraded_perf_df=None):
    rows = []
    windows = [
        (date(2024, 4, 1), date(2024, 4, 2), "1 day",  current_df),
        (date(2024, 7, 1), date(2024, 7, 2), "1 day",  drifted_df),
        (date(2024, 4, 1), date(2024, 4, 8), "1 week", current_df),
        (date(2024, 7, 1), date(2024, 7, 8), "1 week", drifted_df),
    ]
    for ws, we, gran, df in windows:
        for col in NUMERIC_COLS + CATEGORICAL_COLS:
            if col in df.columns:
                rows.append(_make_profile_row(df, col, ws, we, gran))

    # ── Accuracy metric rows (concept drift) ─────────────────────────────────
    # Baseline accuracy metrics (what the model achieved in Q1 2024)
    perf_base = compute_model_performance(baseline_df, window_label="baseline")
    baseline_metrics = {
        "roc_auc_score":  perf_base.roc_auc,
        "f1_score":       perf_base.f1_score,
        "precision":      perf_base.precision,
        "recall":         perf_base.recall,
        "log_loss":       perf_base.log_loss,
        "accuracy_score": perf_base.accuracy,
    }

    # Stable performance window (May 2024 — model still good)
    if stable_perf_df is not None:
        perf_stable = compute_model_performance(stable_perf_df, window_label="stable")
        stable_metrics = {
            "roc_auc_score":  perf_stable.roc_auc,
            "f1_score":       perf_stable.f1_score,
            "precision":      perf_stable.precision,
            "recall":         perf_stable.recall,
            "log_loss":       perf_stable.log_loss,
            "accuracy_score": perf_stable.accuracy,
        }
        for metric, val in stable_metrics.items():
            rows.append(_make_accuracy_row(
                metric, val, date(2024, 5, 1), date(2024, 5, 8), "1 week", "v3.1"
            ))

    # Degraded performance window (Jul 2024 — concept drift)
    if degraded_perf_df is not None:
        perf_deg = compute_model_performance(degraded_perf_df, window_label="degraded")
        degraded_metrics = {
            "roc_auc_score":  perf_deg.roc_auc,
            "f1_score":       perf_deg.f1_score,
            "precision":      perf_deg.precision,
            "recall":         perf_deg.recall,
            "log_loss":       perf_deg.log_loss,
            "accuracy_score": perf_deg.accuracy,
        }
        for metric, val in degraded_metrics.items():
            rows.append(_make_accuracy_row(
                metric, val, date(2024, 7, 1), date(2024, 7, 8), "1 week", "v3.2"
            ))

    # Baseline accuracy rows (for comparison reference line in dashboard)
    for metric, val in baseline_metrics.items():
        rows.append(_make_accuracy_row(
            metric, val, date(2024, 1, 1), date(2024, 3, 31), "1 week", "v3.1"
        ))

    profile_df = pd.DataFrame(rows)
    conn.execute("DROP TABLE IF EXISTS fraud_monitoring.fraud_predictions_profile_metrics")
    conn.execute("""
        CREATE TABLE fraud_monitoring.fraud_predictions_profile_metrics AS
        SELECT * FROM profile_df
    """)


def _make_drift_row(
    reference_df, current_df, col: str,
    window_start: date, window_end: date,
    granularity: str, drift_type: str,
) -> dict:
    ref = reference_df[col].dropna()
    cur = current_df[col].dropna()

    psi = ks_stat = ks_p = chi2_stat = chi2_p = wass = tv = js = linf = None

    if pd.api.types.is_numeric_dtype(ref):
        psi  = round(compute_psi(ref.values, cur.values), 6)
        ks   = stats.ks_2samp(ref.values, cur.values)
        ks_stat, ks_p = round(float(ks.statistic), 6), round(float(ks.pvalue), 6)
        wass = round(float(stats.wasserstein_distance(ref.values, cur.values)), 6)
    else:
        all_cats  = ref.value_counts().index.union(cur.value_counts().index)
        ref_f = (ref.value_counts().reindex(all_cats, fill_value=0).values + 1e-6) / len(ref)
        cur_f = (cur.value_counts().reindex(all_cats, fill_value=0).values + 1e-6) / len(cur)
        psi   = round(float(np.sum((cur_f - ref_f) * np.log(cur_f / ref_f))), 6)
        chi2  = stats.chisquare(cur_f, f_exp=ref_f)
        chi2_stat, chi2_p = round(float(chi2.statistic), 6), round(float(chi2.pvalue), 6)
        tv    = round(float(0.5 * np.sum(np.abs(cur_f - ref_f))), 6)
        js    = round(float(np.sqrt(0.5 * np.sum(
            cur_f * np.log(cur_f / ((cur_f + ref_f) / 2)) +
            ref_f * np.log(ref_f / ((cur_f + ref_f) / 2))
        ))), 6)
        linf  = round(float(np.max(np.abs(cur_f - ref_f))), 6)

    return {
        "window_start":              window_start,
        "window_end":                window_end,
        "granularity":               granularity,
        "drift_type":                drift_type,
        "column_name":               col,
        "data_type":                 "DoubleType" if pd.api.types.is_numeric_dtype(ref) else "StringType",
        "population_stability_index": psi,
        "ks_statistic":              ks_stat,
        "ks_pvalue":                 ks_p,
        "chi_squared_statistic":     chi2_stat,
        "chi_squared_pvalue":        chi2_p,
        "wasserstein_distance":      wass,
        "tv_distance":               tv,
        "js_distance":               js,
        "l_infinity_distance":       linf,
        "monitor_version":           1,
    }


def _create_drift_metrics(conn, baseline_df, current_df, drifted_df):
    rows = []
    windows = [
        (date(2024, 4, 1), date(2024, 4, 2), "1 day",  current_df),
        (date(2024, 7, 1), date(2024, 7, 2), "1 day",  drifted_df),
        (date(2024, 4, 1), date(2024, 4, 8), "1 week", current_df),
        (date(2024, 7, 1), date(2024, 7, 8), "1 week", drifted_df),
    ]
    for ws, we, gran, df in windows:
        for col in NUMERIC_COLS + CATEGORICAL_COLS:
            if col in df.columns and col in baseline_df.columns:
                rows.append(_make_drift_row(
                    baseline_df, df, col, ws, we, gran, "BASELINE"
                ))

    drift_df = pd.DataFrame(rows)
    conn.execute("DROP TABLE IF EXISTS fraud_monitoring.fraud_predictions_drift_metrics")
    conn.execute("""
        CREATE TABLE fraud_monitoring.fraud_predictions_drift_metrics AS
        SELECT * FROM drift_df
    """)
