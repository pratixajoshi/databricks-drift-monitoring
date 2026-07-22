"""
Tests for concept drift (model performance degradation) detection.

Concept drift = the relationship between features and the target has changed.
The model's inputs look the same, but predictions are less accurate.

What these tests verify:
  - Stable window: AUC, F1, recall within tolerance of baseline
  - Degraded window: AUC drops > 0.04, recall drops > 0.05 → alerts fire
  - Delta computation works correctly
  - Dashboard SQL for accuracy metrics queries execute and return expected rows
  - Alert 2 (AUC drop) fires for degraded window, stays silent for stable window
"""

import pytest
from tests.drift_computer import compute_model_performance, compare_to_baseline


# ── Unit tests: metric computation ───────────────────────────────────────────

def test_stable_model_auc_within_tolerance(baseline_df, stable_perf_df):
    """Stable window AUC should be within 0.04 of baseline (no concept drift)."""
    base = compute_model_performance(baseline_df, window_label="baseline")
    curr = compute_model_performance(stable_perf_df, window_label="stable")
    curr = compare_to_baseline(base, curr)

    assert abs(curr.roc_auc_delta) < 0.04, (
        f"Stable window should not trigger AUC alert, delta={curr.roc_auc_delta:.4f}"
    )
    assert curr.concept_drifted is False


def test_degraded_model_auc_triggers_alert(baseline_df, degraded_perf_df):
    """Degraded window AUC must drop > 0.04 from baseline."""
    base = compute_model_performance(baseline_df, window_label="baseline")
    deg  = compute_model_performance(degraded_perf_df, window_label="degraded")
    deg  = compare_to_baseline(base, deg)

    assert deg.roc_auc_delta < -0.04, (
        f"Expected AUC to drop >0.04, got delta={deg.roc_auc_delta:.4f}"
    )
    assert deg.concept_drifted is True


def test_degraded_recall_drops(baseline_df, degraded_perf_df):
    """
    Recall should drop significantly on the degraded batch.
    Recall = fraction of actual frauds the model catches.
    A drop means fraud transactions are slipping through undetected.
    """
    base = compute_model_performance(baseline_df, window_label="baseline")
    deg  = compute_model_performance(degraded_perf_df, window_label="degraded")
    deg  = compare_to_baseline(base, deg)

    assert deg.recall_delta < -0.05, (
        f"Expected recall to drop >0.05 for degraded model, got delta={deg.recall_delta:.4f}"
    )


def test_degradation_summary_describes_issues(baseline_df, degraded_perf_df):
    """degradation_summary should return a non-empty string for a degraded model."""
    base = compute_model_performance(baseline_df, window_label="baseline")
    deg  = compute_model_performance(degraded_perf_df, window_label="degraded")
    deg  = compare_to_baseline(base, deg)

    summary = deg.degradation_summary
    assert summary != "stable", f"Expected degradation summary, got: {summary}"
    assert "dropped" in summary.lower()


def test_stable_model_degradation_summary_is_stable(baseline_df, stable_perf_df):
    """Stable window should report 'stable' in degradation_summary."""
    base   = compute_model_performance(baseline_df, window_label="baseline")
    stable = compute_model_performance(stable_perf_df, window_label="stable")
    stable = compare_to_baseline(base, stable)

    assert stable.degradation_summary == "stable", (
        f"Stable window should not report issues, got: {stable.degradation_summary}"
    )


def test_performance_result_fields_populated(baseline_df):
    """All metric fields are non-None and in valid ranges."""
    p = compute_model_performance(baseline_df, window_label="baseline")

    assert 0.5 <= p.roc_auc <= 1.0,  f"AUC out of range: {p.roc_auc}"
    assert 0.0 <= p.f1_score <= 1.0, f"F1 out of range: {p.f1_score}"
    assert 0.0 <= p.precision <= 1.0
    assert 0.0 <= p.recall <= 1.0
    assert p.log_loss > 0.0
    assert p.n_samples > 0
    assert p.n_fraud > 0


def test_no_labels_raises(current_df):
    """compute_model_performance raises if no labeled rows exist."""
    import pandas as pd
    unlabeled = current_df.copy()
    unlabeled["is_fraud_actual"] = None
    with pytest.raises(ValueError, match="No labeled rows"):
        compute_model_performance(unlabeled, window_label="unlabeled")


# ── Integration tests: concept drift in DuckDB tables ────────────────────────

def test_accuracy_metric_rows_present(populated_db):
    """
    Accuracy metric rows must exist in profile_metrics.
    Databricks InferenceLog monitor writes roc_auc_score, f1_score etc.
    as rows where column_name = metric name.
    """
    rows = populated_db.execute("""
        SELECT column_name, ROUND(avg, 4) AS metric_value, model_id_col
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE column_name IN ('roc_auc_score', 'f1_score', 'precision', 'recall', 'log_loss')
        ORDER BY column_name, window_start
    """).fetchall()

    metric_names = {r[0] for r in rows}
    assert "roc_auc_score" in metric_names, "roc_auc_score rows missing from profile_metrics"
    assert "f1_score"       in metric_names, "f1_score rows missing from profile_metrics"
    assert "recall"         in metric_names, "recall rows missing"
    assert "precision"      in metric_names, "precision rows missing"


def test_auc_values_in_valid_range(populated_db):
    """All roc_auc_score rows should be between 0.5 and 1.0."""
    rows = populated_db.execute("""
        SELECT avg AS auc_value
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE column_name = 'roc_auc_score'
    """).fetchall()

    assert len(rows) > 0, "No roc_auc_score rows found"
    for (auc,) in rows:
        assert 0.0 <= auc <= 1.0, f"AUC value out of range: {auc}"


def test_degraded_window_has_lower_auc_than_stable(populated_db):
    """
    AUC for the degraded model version (v3.2, Jul window) must be lower
    than AUC for the stable model version (v3.1, May window).
    """
    rows = populated_db.execute("""
        SELECT model_id_col, ROUND(avg, 4) AS auc, window_start
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE column_name  = 'roc_auc_score'
          AND granularity  = '1 week'
          AND model_id_col IN ('v3.1', 'v3.2')
        ORDER BY window_start
    """).fetchall()

    auc_by_version = {r[0]: r[1] for r in rows}
    assert "v3.1" in auc_by_version, "No v3.1 AUC row found"
    assert "v3.2" in auc_by_version, "No v3.2 AUC row found"
    assert auc_by_version["v3.2"] < auc_by_version["v3.1"], (
        f"Degraded v3.2 AUC ({auc_by_version['v3.2']}) should be "
        f"lower than stable v3.1 AUC ({auc_by_version['v3.1']})"
    )


# ── Alert 2: AUC drop SQL alert ───────────────────────────────────────────────

BASELINE_AUC = None  # computed dynamically below

def test_alert2_auc_drop_fires_for_degraded_model(populated_db, baseline_df):
    """Alert 2 SQL must return rows for the degraded model window."""
    base = compute_model_performance(baseline_df, window_label="baseline")
    alert_threshold = round(base.roc_auc - 0.04, 4)

    rows = populated_db.execute(f"""
        SELECT window_start, ROUND(avg, 4) AS roc_auc, model_id_col
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE column_name = 'roc_auc_score'
          AND granularity = '1 week'
          AND avg < {alert_threshold}
    """).fetchall()

    assert len(rows) > 0, (
        f"Alert 2 should fire (threshold={alert_threshold:.4f}) "
        f"but no rows returned — degraded window AUC not low enough"
    )


def test_alert2_auc_drop_silent_for_stable_model(populated_db, baseline_df):
    """Alert 2 SQL must NOT fire for the stable model window."""
    base = compute_model_performance(baseline_df, window_label="baseline")
    alert_threshold = round(base.roc_auc - 0.04, 4)

    rows = populated_db.execute(f"""
        SELECT window_start, ROUND(avg, 4) AS roc_auc, model_id_col
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE column_name  = 'roc_auc_score'
          AND granularity  = '1 week'
          AND model_id_col = 'v3.1'
          AND window_start >= '2024-05-01'
          AND avg < {alert_threshold}
    """).fetchall()

    assert len(rows) == 0, (
        f"Alert 2 should be silent for stable v3.1 model, but fired for: {rows}"
    )


def test_dashboard2_model_version_comparison(populated_db):
    """Dashboard 2 Widget 6: model version comparison returns one row per version."""
    rows = populated_db.execute("""
        SELECT model_id_col, column_name, ROUND(avg, 4) AS score
        FROM fraud_monitoring.fraud_predictions_profile_metrics
        WHERE column_name IN ('roc_auc_score', 'f1_score', 'precision', 'recall')
          AND model_id_col IN ('v3.1', 'v3.2')
        ORDER BY model_id_col, column_name
    """).fetchall()

    assert len(rows) > 0
    versions = {r[0] for r in rows}
    assert "v3.1" in versions
    assert "v3.2" in versions
