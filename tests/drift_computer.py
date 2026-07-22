"""
Local drift computation using scipy — mirrors what Databricks Lakehouse Monitoring
computes automatically.

DATA DRIFT (feature distribution shift):
  PSI < 0.10  → no significant change
  PSI < 0.20  → moderate change
  PSI >= 0.20 → significant change (alert)

CONCEPT DRIFT (model performance degradation):
  Measured by comparing current-window accuracy metrics to a baseline.
  Alert thresholds are model-specific; typical starting points:
    AUC drop  > 0.04  → investigate
    F1 drop   > 0.05  → investigate
    Precision drop > 0.05  and recall stable → threshold problem
    Recall drop    > 0.05  and precision stable → model missing fraud
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
from typing import Optional
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, log_loss, accuracy_score,
)


@dataclass
class DriftResult:
    column_name: str
    psi: Optional[float]
    ks_statistic: Optional[float]
    ks_pvalue: Optional[float]
    chi2_statistic: Optional[float]
    chi2_pvalue: Optional[float]
    wasserstein: Optional[float]

    @property
    def psi_severity(self) -> str:
        if self.psi is None:
            return "N/A"
        if self.psi >= 0.20:
            return "SIGNIFICANT"
        if self.psi >= 0.10:
            return "MODERATE"
        return "STABLE"

    @property
    def drifted(self) -> bool:
        return self.psi_severity == "SIGNIFICANT"


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    Population Stability Index.
    Matches Databricks implementation: bins from reference quantiles,
    small epsilon to avoid log(0).
    """
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    _, bin_edges = np.histogram(ref, bins=n_bins)
    bin_edges[0]  -= 1e-9
    bin_edges[-1] += 1e-9
    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    cur_counts, _ = np.histogram(cur, bins=bin_edges)
    ref_pct = (ref_counts + 1e-6) / len(ref)
    cur_pct = (cur_counts + 1e-6) / len(cur)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_numeric_drift(
    reference: pd.Series, current: pd.Series
) -> DriftResult:
    ref = reference.dropna().values
    cur = current.dropna().values
    psi = compute_psi(ref, cur)
    ks_stat, ks_p = stats.ks_2samp(ref, cur)
    wass = float(stats.wasserstein_distance(ref, cur))
    return DriftResult(
        column_name=reference.name,
        psi=round(psi, 6),
        ks_statistic=round(ks_stat, 6),
        ks_pvalue=round(ks_p, 6),
        chi2_statistic=None,
        chi2_pvalue=None,
        wasserstein=round(wass, 6),
    )


def compute_categorical_drift(
    reference: pd.Series, current: pd.Series
) -> DriftResult:
    all_cats = reference.value_counts().index.union(current.value_counts().index)
    ref_counts = reference.value_counts().reindex(all_cats, fill_value=0)
    cur_counts = current.value_counts().reindex(all_cats, fill_value=0)
    chi2_stat, chi2_p = stats.chisquare(
        cur_counts + 1e-6,
        f_exp=(ref_counts + 1e-6) * len(current) / len(reference),
    )
    # PSI for categorical via frequency bins
    ref_pct = (ref_counts.values + 1e-6) / len(reference)
    cur_pct = (cur_counts.values + 1e-6) / len(current)
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return DriftResult(
        column_name=reference.name,
        psi=round(psi, 6),
        ks_statistic=None,
        ks_pvalue=None,
        chi2_statistic=round(chi2_stat, 6),
        chi2_pvalue=round(chi2_p, 6),
        wasserstein=None,
    )


def run_drift_scan(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[DriftResult]:
    results = []
    for col in numeric_cols:
        if col in reference_df.columns and col in current_df.columns:
            results.append(compute_numeric_drift(reference_df[col], current_df[col]))
    for col in categorical_cols:
        if col in reference_df.columns and col in current_df.columns:
            results.append(compute_categorical_drift(reference_df[col], current_df[col]))
    return results


# ── Concept drift (model performance) ────────────────────────────────────────

@dataclass
class PerformanceResult:
    """
    Model performance for one time window.

    How to read these metrics:
      roc_auc   — overall discrimination ability (higher = better).
                  Threshold-independent; best single metric for imbalanced classes.
                  Databricks alert default: drop > 0.04 from baseline.
      f1_score  — harmonic mean of precision and recall.
                  Use when both false positives and false negatives matter equally.
      precision — of all transactions flagged FRAUD, how many were real fraud.
                  Low precision → too many false alarms (investigator fatigue).
      recall    — of all actual frauds, how many did the model catch.
                  Low recall → fraud slipping through undetected (high business cost).
      log_loss  — probabilistic accuracy of the score itself (lower = better).
                  Sensitive to poorly calibrated scores; rises before AUC drops.
      accuracy  — overall correct rate. Misleading at 0.17% fraud rate;
                  a model predicting LEGITIMATE always gets 99.83% accuracy.
    """
    window_label: str
    roc_auc: float
    f1_score: float
    precision: float
    recall: float
    log_loss: float
    accuracy: float
    n_samples: int
    n_fraud: int

    # Deltas vs baseline — populated by compare_to_baseline()
    roc_auc_delta:   Optional[float] = None
    f1_delta:        Optional[float] = None
    precision_delta: Optional[float] = None
    recall_delta:    Optional[float] = None
    log_loss_delta:  Optional[float] = None

    @property
    def concept_drifted(self) -> bool:
        """True if any key metric dropped beyond typical alert thresholds."""
        if self.roc_auc_delta is not None and self.roc_auc_delta < -0.04:
            return True
        if self.f1_delta is not None and self.f1_delta < -0.05:
            return True
        if self.recall_delta is not None and self.recall_delta < -0.05:
            return True
        return False

    @property
    def degradation_summary(self) -> str:
        issues = []
        if self.roc_auc_delta is not None and self.roc_auc_delta < -0.04:
            issues.append(f"AUC dropped {self.roc_auc_delta:+.3f}")
        if self.recall_delta is not None and self.recall_delta < -0.05:
            issues.append(f"Recall dropped {self.recall_delta:+.3f} (fraud slipping through)")
        if self.precision_delta is not None and self.precision_delta < -0.05:
            issues.append(f"Precision dropped {self.precision_delta:+.3f} (more false alarms)")
        if self.f1_delta is not None and self.f1_delta < -0.05:
            issues.append(f"F1 dropped {self.f1_delta:+.3f}")
        return "; ".join(issues) if issues else "stable"


def compute_model_performance(
    df: pd.DataFrame,
    label_col: str = "is_fraud_actual",
    score_col: str = "fraud_score",
    threshold: float = 0.5,
    window_label: str = "current",
) -> PerformanceResult:
    """
    Compute model performance metrics from an inference log slice.

    Requires rows where is_fraud_actual is not null (ground-truth label populated).
    In production these are T+7 day labelled rows. For new windows without labels yet,
    use the score distribution PSI (data drift) as the leading indicator instead.
    """
    labeled = df[[label_col, score_col]].dropna()
    if len(labeled) == 0:
        raise ValueError(f"No labeled rows in window '{window_label}' — labels not yet populated")

    y_true = labeled[label_col].astype(int).values
    y_score = labeled[score_col].clip(1e-7, 1 - 1e-7).values
    y_pred = (y_score >= threshold).astype(int)

    return PerformanceResult(
        window_label=window_label,
        roc_auc=round(float(roc_auc_score(y_true, y_score)), 6),
        f1_score=round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        log_loss=round(float(log_loss(y_true, y_score)), 6),
        accuracy=round(float(accuracy_score(y_true, y_pred)), 6),
        n_samples=len(labeled),
        n_fraud=int(y_true.sum()),
    )


def compare_to_baseline(
    baseline: PerformanceResult,
    current: PerformanceResult,
) -> PerformanceResult:
    """Populate delta fields on current relative to baseline."""
    current.roc_auc_delta   = round(current.roc_auc   - baseline.roc_auc,   6)
    current.f1_delta        = round(current.f1_score   - baseline.f1_score,  6)
    current.precision_delta = round(current.precision  - baseline.precision, 6)
    current.recall_delta    = round(current.recall     - baseline.recall,    6)
    current.log_loss_delta  = round(current.log_loss   - baseline.log_loss,  6)
    return current
