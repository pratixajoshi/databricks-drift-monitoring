"""
Synthetic data generator matching the Kaggle Credit Card Fraud dataset schema.

Produces a pandas DataFrame with the exact column names used in:
  platform/02_create_inference_table.py
  teams/fraud_detection/01_load_sample_data.py

No actual Kaggle data is required to run tests.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone


def make_inference_log(
    n: int = 10_000,
    seed: int = 42,
    fraud_rate: float = 0.00173,
    start_date: str = "2024-04-01",
    model_version: str = "v3.1",
) -> pd.DataFrame:
    """
    Generate n synthetic fraud prediction rows matching the fraud_predictions schema.
    V1-V28 are drawn from N(0,1); Amount from log-normal; fraud_score is a simple
    linear combination of V14, V17, V12, V10 — same formula as teams/fraud_detection/01_load_sample_data.py.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(n * fraud_rate))
    n_legit = n - n_fraud

    def _block(size, fraud: bool):
        v = rng.standard_normal((size, 28))
        if fraud:
            v[:, 13] -= 4.0   # V14 strongly negative for fraud (index 13)
            v[:, 16] -= 3.0   # V17
            v[:, 11] -= 2.5   # V12
            v[:, 9]  -= 2.0   # V10
        amount = rng.lognormal(mean=3.5, sigma=1.5, size=size).clip(0.5, 25_000)
        score = np.clip(
            0.5
            + v[:, 13] * -0.12
            + v[:, 16] * -0.10
            + v[:, 11] * -0.09
            + v[:, 9]  * -0.08
            + amount   *  0.0001,
            0.0, 1.0,
        )
        return v, amount, score, fraud

    rows = []
    base_ts = datetime.fromisoformat(start_date)
    for i, (v, amount, score, is_fraud) in enumerate(
        [*[_block(1, True) for _ in range(n_fraud)],
         *[_block(1, False) for _ in range(n_legit)]]
    ):
        ts = base_ts + timedelta(seconds=int(rng.integers(0, 86_400 * 90)))
        rows.append({
            "transaction_id":  f"txn_{seed}_{i:08d}",
            "transaction_ts":  ts,
            **{f"V{j+1}": float(v[0, j]) for j in range(28)},
            "Amount":          float(amount[0]),
            "fraud_score":     float(score[0]),
            "fraud_decision":  "FRAUD" if score[0] >= 0.5 else "LEGITIMATE",
            "model_version":   model_version,
            "is_fraud_actual": int(is_fraud),
            "scored_by":       f"test_job_{seed}",
            "ingested_ts":     datetime.now(timezone.utc),
        })

    df = pd.DataFrame(rows)
    df["transaction_ts"] = pd.to_datetime(df["transaction_ts"])
    df["ingested_ts"]    = pd.to_datetime(df["ingested_ts"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_degraded_predictions(
    n: int = 5_000,
    seed: int = 55,
    start_date: str = "2024-07-01",
    model_version: str = "v3.2",
    auc_degradation: float = 0.10,
) -> pd.DataFrame:
    """
    Generate an inference batch where the model has degraded significantly.

    Simulates concept drift: the fraud signal features (V14, V17, V12, V10) that
    the model relies on are now noisy — real fraud transactions look more like
    legitimate ones, so the model misses them (recall drops).

    auc_degradation controls severity: 0.10 = severe degradation (AUC ~0.60).
    """
    rng = np.random.default_rng(seed)
    fraud_rate = 0.00173
    n_fraud = max(5, int(n * fraud_rate))
    n_legit = n - n_fraud

    base_ts = datetime.fromisoformat(start_date)
    rows = []

    for i in range(n_fraud):
        v = rng.standard_normal(28)
        # Concept drift: fraudsters now mimic legitimate transactions.
        # Features that used to separate fraud (large negative V14, V17, V12, V10)
        # now look like legitimate (near zero or positive). The model was trained
        # on the old pattern and misses these — they score BELOW 0.5 threshold,
        # causing false negatives (recall drops).
        shift = auc_degradation * 40  # 0.10 * 40 = 4.0 → fully reverses the fraud signal
        v[13] += shift * rng.random()   # V14 shifted positive → fraud_score drops below 0.5
        v[16] += shift * rng.random()   # V17 similarly neutralized
        v[11] += shift * rng.random()
        v[9]  += shift * rng.random()
        amount = rng.lognormal(3.5, 1.5)
        score = float(np.clip(0.5 + v[13]*-0.12 + v[16]*-0.10 + v[11]*-0.09 + v[9]*-0.08 + amount*0.0001, 0, 1))
        ts = base_ts + timedelta(seconds=int(rng.integers(0, 86_400 * 7)))
        rows.append({
            "transaction_id": f"txn_deg_{i:08d}",
            "transaction_ts": ts,
            **{f"V{j+1}": float(v[j]) for j in range(28)},
            "Amount": float(amount),
            "fraud_score": score,
            "fraud_decision": "FRAUD" if score >= 0.5 else "LEGITIMATE",
            "model_version": model_version,
            "is_fraud_actual": 1,
            "scored_by": "test_job_degraded",
            "ingested_ts": datetime.now(timezone.utc),
        })

    for i in range(n_legit):
        v = rng.standard_normal(28)
        amount = rng.lognormal(3.5, 1.5)
        score = float(np.clip(0.5 + v[13]*-0.12 + v[16]*-0.10 + v[11]*-0.09 + v[9]*-0.08 + amount*0.0001, 0, 1))
        ts = base_ts + timedelta(seconds=int(rng.integers(0, 86_400 * 7)))
        rows.append({
            "transaction_id": f"txn_deg_{n_fraud+i:08d}",
            "transaction_ts": ts,
            **{f"V{j+1}": float(v[j]) for j in range(28)},
            "Amount": float(amount),
            "fraud_score": score,
            "fraud_decision": "FRAUD" if score >= 0.5 else "LEGITIMATE",
            "model_version": model_version,
            "is_fraud_actual": 0,
            "scored_by": "test_job_degraded",
            "ingested_ts": datetime.now(timezone.utc),
        })

    df = pd.DataFrame(rows)
    df["transaction_ts"] = pd.to_datetime(df["transaction_ts"])
    df["ingested_ts"]    = pd.to_datetime(df["ingested_ts"])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def make_stable_predictions(
    n: int = 5_000,
    seed: int = 77,
    start_date: str = "2024-05-01",
    model_version: str = "v3.1",
) -> pd.DataFrame:
    """
    Generate an inference batch where model performance is stable (no concept drift).
    Uses the same feature separation as baseline so AUC stays close to baseline.
    """
    return make_inference_log(n=n, seed=seed, start_date=start_date, model_version=model_version)


def make_drifted_batch(n: int = 5_000, seed: int = 7) -> pd.DataFrame:
    """
    Generate a batch with significant drift injected:
      - V14 mean shifted from ~0 to +3  (PSI will exceed 0.20)
      - Amount scale doubled             (PSI will exceed 0.20)
      - model_version changed to v3.2    (new categorical value)
    """
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, 28))
    v[:, 13] += 3.0   # V14 large positive shift
    amount = rng.lognormal(mean=6.5, sigma=2.2, size=n).clip(0.5, 200_000)  # heavily shifted scale
    score = np.clip(
        0.5
        + v[:, 13] * -0.12
        + v[:, 16] * -0.10
        + v[:, 11] * -0.09
        + v[:, 9]  * -0.08
        + amount   *  0.0001,
        0.0, 1.0,
    )
    base_ts = datetime(2024, 7, 1)
    rows = []
    for i in range(n):
        ts = base_ts + timedelta(seconds=int(rng.integers(0, 86_400 * 7)))
        rows.append({
            "transaction_id":  f"txn_drift_{i:08d}",
            "transaction_ts":  ts,
            **{f"V{j+1}": float(v[i, j]) for j in range(28)},
            "Amount":          float(amount[i]),
            "fraud_score":     float(score[i]),
            "fraud_decision":  "FRAUD" if score[i] >= 0.5 else "LEGITIMATE",
            "model_version":   "v3.2",
            "is_fraud_actual": int(score[i] >= 0.5),
            "scored_by":       "test_job_drift",
            "ingested_ts":     datetime.now(timezone.utc),
        })
    df = pd.DataFrame(rows)
    df["transaction_ts"] = pd.to_datetime(df["transaction_ts"])
    df["ingested_ts"]    = pd.to_datetime(df["ingested_ts"])
    return df
