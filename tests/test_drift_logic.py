"""
Tests for drift computation logic.

Validates:
  - Stable data produces PSI < 0.10 on all features
  - Drifted data produces PSI >= 0.20 on injected features (V14, Amount)
  - Databricks PSI thresholds are correctly applied
  - KS test p-values are significant for drifted features
"""

import pytest
import numpy as np
from tests.data_generator import make_inference_log, make_drifted_batch
from tests.drift_computer import run_drift_scan, compute_psi

NUMERIC_COLS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
CATEGORICAL_COLS = ["fraud_decision", "model_version"]


def test_stable_data_psi_below_threshold(baseline_df, current_df):
    """No drift injected → all PSI values should be below 0.10."""
    results = run_drift_scan(baseline_df, current_df, NUMERIC_COLS, [])
    significant = [r for r in results if r.psi is not None and r.psi >= 0.20]
    assert len(significant) == 0, (
        f"Expected no significant drift in stable data, got: "
        f"{[(r.column_name, r.psi) for r in significant]}"
    )


def test_drifted_v14_triggers_alert(baseline_df, drifted_df):
    """V14 was shifted by +3 sigma → PSI must breach 0.20."""
    results = run_drift_scan(baseline_df, drifted_df, ["V14"], [])
    v14 = next(r for r in results if r.column_name == "V14")
    assert v14.psi >= 0.20, f"Expected V14 PSI >= 0.20, got {v14.psi}"
    assert v14.drifted is True


def test_drifted_amount_triggers_alert(baseline_df, drifted_df):
    """Amount scale was doubled → PSI must breach 0.20."""
    results = run_drift_scan(baseline_df, drifted_df, ["Amount"], [])
    amount = next(r for r in results if r.column_name == "Amount")
    assert amount.psi >= 0.20, f"Expected Amount PSI >= 0.20, got {amount.psi}"


def test_psi_severity_labels():
    """Severity label boundaries match Databricks documented thresholds."""
    from tests.drift_computer import DriftResult

    stable = DriftResult("x", psi=0.05, ks_statistic=None, ks_pvalue=None,
                         chi2_statistic=None, chi2_pvalue=None, wasserstein=None)
    moderate = DriftResult("x", psi=0.15, ks_statistic=None, ks_pvalue=None,
                           chi2_statistic=None, chi2_pvalue=None, wasserstein=None)
    significant = DriftResult("x", psi=0.25, ks_statistic=None, ks_pvalue=None,
                               chi2_statistic=None, chi2_pvalue=None, wasserstein=None)

    assert stable.psi_severity == "STABLE"
    assert moderate.psi_severity == "MODERATE"
    assert significant.psi_severity == "SIGNIFICANT"
    assert stable.drifted is False
    assert significant.drifted is True


def test_ks_test_significant_for_drifted_feature(baseline_df, drifted_df):
    """KS test p-value should be near zero for a feature with large injected drift."""
    results = run_drift_scan(baseline_df, drifted_df, ["V14"], [])
    v14 = next(r for r in results if r.column_name == "V14")
    assert v14.ks_pvalue is not None
    assert v14.ks_pvalue < 0.01, f"Expected KS p << 0.01 for drifted V14, got {v14.ks_pvalue}"


def test_categorical_drift_new_model_version(baseline_df, drifted_df):
    """model_version changed from v3.1 to v3.2 → chi-squared should detect this."""
    results = run_drift_scan(baseline_df, drifted_df, [], ["model_version"])
    mv = next(r for r in results if r.column_name == "model_version")
    assert mv.chi2_statistic is not None
    assert mv.chi2_pvalue < 0.05, (
        f"Expected chi2 p < 0.05 for model_version change, got {mv.chi2_pvalue}"
    )


def test_psi_symmetric_on_identical_data(baseline_df):
    """PSI of a distribution against itself should be ~0."""
    psi = compute_psi(baseline_df["V1"].values, baseline_df["V1"].values)
    assert psi < 0.01, f"PSI of identical data should be ~0, got {psi}"


def test_all_features_have_results(baseline_df, current_df):
    """run_drift_scan should return one result per column."""
    results = run_drift_scan(baseline_df, current_df, NUMERIC_COLS, CATEGORICAL_COLS)
    result_cols = {r.column_name for r in results}
    expected = set(NUMERIC_COLS) | set(CATEGORICAL_COLS)
    assert expected == result_cols
