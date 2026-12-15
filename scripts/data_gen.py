"""
data_gen.py
-----------
Generates a synthetic Fannie Mae–style loan-performance panel.

Loan States (index):
    0 – Current
    1 – 30-59 DPD   (days past due)
    2 – 60-89 DPD
    3 – 90+ DPD / Severely Delinquent
    4 – Default      (absorbing)
    5 – Prepaid      (absorbing)

Produces: data/synthetic_loans.parquet
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ─────────────────────────────────────────────
# Realistic base transition probability matrices
# Calibrated roughly to Fannie Mae historical data
# ─────────────────────────────────────────────

STATES = ["Current", "30-59 DPD", "60-89 DPD", "90+ DPD", "Default", "Prepaid"]
N_STATES = len(STATES)

# Base TPM — rows are "from", cols are "to"
BASE_TPM = np.array(
    [
        # Cur    30-59  60-89  90+    Def    Pre
        [0.9200, 0.0250, 0.0020, 0.0005, 0.0005, 0.0520],  # Current
        [0.6500, 0.1500, 0.1300, 0.0500, 0.0100, 0.0100],  # 30-59 DPD
        [0.3500, 0.1200, 0.2500, 0.2300, 0.0350, 0.0150],  # 60-89 DPD
        [0.1200, 0.0500, 0.1000, 0.4500, 0.2600, 0.0200],  # 90+ DPD
        [0.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.0000],  # Default (absorbing)
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],  # Prepaid (absorbing)
    ],
    dtype=float,
)

# Cohort-specific risk multipliers on delinquency transitions
COHORT_RISK = {
    2018: 0.80,   # pre-COVID, benign credit environment
    2019: 0.90,
    2020: 1.50,   # COVID shock vintage — higher stress
    2021: 1.10,
    2022: 1.20,   # rising-rate environment
}

VINTAGE_YEARS = sorted(COHORT_RISK.keys())
N_LOANS_PER_COHORT = 10_000
MAX_LOAN_AGE = 24   # months simulated per loan


def _build_cohort_tpm(vintage: int) -> np.ndarray:
    """Apply cohort risk multiplier and re-normalize each row."""
    risk = COHORT_RISK[vintage]
    tpm = BASE_TPM.copy()
    # Increase delinquency transitions proportionally for non-absorbing states
    for i in range(4):   # Current … 90+ DPD
        # Scale bad-state transitions (cols 1-4) by risk factor
        bad_cols = [1, 2, 3, 4]
        tpm[i, bad_cols] *= risk
        # Re-normalize row
        row_sum = tpm[i].sum()
        tpm[i] /= row_sum
    return tpm


def _sample_loan_features(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample initial loan characteristics."""
    fico = rng.integers(580, 800, size=n)
    ltv  = rng.uniform(60, 97, size=n)
    rate = rng.uniform(2.5, 7.5, size=n)
    upb  = rng.integers(80_000, 750_000, size=n)
    return pd.DataFrame({"fico": fico, "ltv": ltv, "rate": rate, "initial_upb": upb})


def _simulate_loans(vintage: int, rng: np.random.Generator) -> pd.DataFrame:
    n = N_LOANS_PER_COHORT
    tpm = _build_cohort_tpm(vintage)
    features = _sample_loan_features(n, rng)

    loan_ids  = np.arange(n) + vintage * N_LOANS_PER_COHORT
    records   = []

    # All loans start in "Current" state
    states = np.zeros(n, dtype=int)

    for age in range(MAX_LOAN_AGE + 1):
        upb_factor = np.maximum(0.0, 1.0 - age * 0.004)   # simple amortisation proxy
        current_upb = features["initial_upb"].values * upb_factor

        df_slice = pd.DataFrame(
            {
                "loan_id":    loan_ids,
                "vintage":    vintage,
                "loan_age":   age,
                "state_idx":  states,
                "state":      [STATES[s] for s in states],
                "fico":       features["fico"].values,
                "ltv":        features["ltv"].values,
                "rate":       features["rate"].values,
                "current_upb": current_upb,
            }
        )
        records.append(df_slice)

        # Transition — absorbing states stay put
        new_states = states.copy()
        for loan_i in range(n):
            s = states[loan_i]
            if s in (4, 5):   # absorbing
                continue
            new_states[loan_i] = rng.choice(N_STATES, p=tpm[s])
        states = new_states

    panel = pd.concat(records, ignore_index=True)
    return panel


def generate_and_save(output_path: str = None, seed: int = 42) -> pd.DataFrame:
    base = Path(__file__).resolve().parent.parent / "data"
    base.mkdir(parents=True, exist_ok=True)
    output_path = output_path or str(base / "synthetic_loans.parquet")

    rng = np.random.default_rng(seed)
    cohorts = [_simulate_loans(v, rng) for v in VINTAGE_YEARS]
    panel = pd.concat(cohorts, ignore_index=True)

    # Derive transition pairs (for MLE)
    panel = panel.sort_values(["loan_id", "loan_age"]).reset_index(drop=True)
    panel["next_state_idx"] = (
        panel.groupby("loan_id")["state_idx"].shift(-1)
    )
    panel["next_state"] = (
        panel.groupby("loan_id")["state"].shift(-1)
    )

    panel.to_parquet(output_path, index=False)
    print(f"Saved {len(panel):,} rows → {output_path}")
    return panel


if __name__ == "__main__":
    generate_and_save()
