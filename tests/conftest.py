"""
Shared fixtures for the local test suite.

These tests run entirely on your laptop using pandas + scipy + duckdb.
No Spark, no Databricks SDK, no cluster needed.

Purpose: verify that
  1. The synthetic data generator produces the right schema
  2. Data drift computations (PSI, KS, chi-squared) match Databricks thresholds
  3. Concept drift computations (AUC, F1, precision, recall) detect degradation
  4. All dashboard SQL queries execute without errors against realistic data
  5. Alert thresholds fire and stay silent under the correct conditions
"""

import pytest
import duckdb
from tests.data_generator import (
    make_inference_log,
    make_drifted_batch,
    make_degraded_predictions,
    make_stable_predictions,
)


@pytest.fixture(scope="session")
def db():
    """In-memory DuckDB connection, shared across all tests in the session."""
    conn = duckdb.connect(":memory:")
    yield conn
    conn.close()


@pytest.fixture(scope="session")
def baseline_df():
    """Q1 2024 baseline — 30k rows, model v3.1, no drift injected."""
    return make_inference_log(n=30_000, seed=42, fraud_rate=0.00173,
                               start_date="2024-01-01")


@pytest.fixture(scope="session")
def current_df():
    """Apr 2024 window — 5k rows, same distribution as baseline (no drift)."""
    return make_inference_log(n=5_000, seed=99, fraud_rate=0.00173,
                               start_date="2024-04-01")


@pytest.fixture(scope="session")
def drifted_df():
    """Jul 2024 window — 5k rows, significant DATA drift on V14 and Amount."""
    return make_drifted_batch(n=5_000, seed=7)


@pytest.fixture(scope="session")
def stable_perf_df():
    """May 2024 window — model performance stable, AUC close to baseline."""
    return make_stable_predictions(n=5_000, seed=77, start_date="2024-05-01")


@pytest.fixture(scope="session")
def degraded_perf_df():
    """Jul 2024 window — model CONCEPT DRIFT: fraud features noisy, recall drops."""
    return make_degraded_predictions(n=5_000, seed=55, start_date="2024-07-01",
                                      auc_degradation=0.10)


@pytest.fixture(scope="session")
def populated_db(db, baseline_df, current_df, drifted_df, stable_perf_df, degraded_perf_df):
    """DuckDB with all tables populated — data drift + concept drift windows."""
    from tests.db_builder import build_tables
    build_tables(db, baseline_df, current_df, drifted_df,
                 stable_perf_df=stable_perf_df,
                 degraded_perf_df=degraded_perf_df)
    return db
