"""
markov.py
---------
Markov Chain fitting and analysis engine.

Workflow:
    1. Count observed transitions from the panel → transition count matrix C
    2. MLE estimate: T[i,j] = C[i,j] / sum_j(C[i,j])
    3. Identify absorbing states (Default, Prepaid)
    4. Partition TPM into Q (transient→transient) and R (transient→absorbing)
    5. Fundamental matrix: N = (I - Q)^{-1}
    6. Absorption probabilities: B = N × R
    7. Steady-state via power iteration
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import inv

STATES      = ["Current", "30-59 DPD", "60-89 DPD", "90+ DPD", "Default", "Prepaid"]
N_STATES    = len(STATES)
ABSORBING   = {4, 5}   # Default, Prepaid
TRANSIENT   = [i for i in range(N_STATES) if i not in ABSORBING]


# ─────────────────────────────────────────────────────────────
# MLE Estimation
# ─────────────────────────────────────────────────────────────

def fit_tpm(
    panel: pd.DataFrame,
    vintage: int | None = None,
    stress_multiplier: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit a Transition Probability Matrix via MLE from observed state transitions.

    Parameters
    ----------
    panel : pd.DataFrame  — must have columns state_idx, next_state_idx, vintage
    vintage : optional filter on vintage year
    stress_multiplier : >1.0 worsens delinquency transition rates

    Returns
    -------
    count_matrix : (N_STATES, N_STATES) raw counts
    tpm          : (N_STATES, N_STATES) row-normalised probabilities
    """
    # Encode (origin, destination) as one index per observed transition.
    valid = panel["next_state_idx"].notna()
    if vintage is not None:
        valid &= panel["vintage"].eq(vintage)
    origin = panel.loc[valid, "state_idx"].to_numpy(dtype=int)
    destination = panel.loc[valid, "next_state_idx"].to_numpy(dtype=int)
    C = np.bincount(origin * N_STATES + destination,
                    minlength=N_STATES ** 2).reshape(N_STATES, N_STATES).astype(float)

    # MLE normalisation
    tpm = np.zeros_like(C)
    for i in range(N_STATES):
        row_sum = C[i].sum()
        if row_sum > 0:
            tpm[i] = C[i] / row_sum
        else:
            tpm[i, i] = 1.0   # self-loop if no observations

    # Apply stress: scale bad-destination columns for transient states
    if stress_multiplier != 1.0:
        bad_cols = [1, 2, 3, 4]
        for i in TRANSIENT:
            tpm[i, bad_cols] *= stress_multiplier
            # Re-normalise
            rs = tpm[i].sum()
            tpm[i] /= rs

    return C, tpm


# ─────────────────────────────────────────────────────────────
# Absorbing Chain Analysis
# ─────────────────────────────────────────────────────────────

def fundamental_matrix(tpm: np.ndarray) -> dict:
    """
    Compute the fundamental matrix N and absorption probabilities B.

    Returns dict with:
        Q  : transient → transient sub-matrix
        R  : transient → absorbing sub-matrix
        N  : fundamental matrix (I - Q)^{-1}
        B  : absorption probability matrix
        t  : expected steps to absorption per transient state
    """
    Q = tpm[np.ix_(TRANSIENT, TRANSIENT)]
    R = tpm[np.ix_(TRANSIENT, sorted(ABSORBING))]
    I = np.eye(len(TRANSIENT))
    N = inv(I - Q)
    B = N @ R
    t = N.sum(axis=1)   # expected steps before absorption

    return {"Q": Q, "R": R, "N": N, "B": B, "t": t}


# ─────────────────────────────────────────────────────────────
# Steady-State via Power Iteration
# ─────────────────────────────────────────────────────────────

def steady_state(tpm: np.ndarray, max_iter: int = 10_000, tol: float = 1e-10) -> np.ndarray:
    """
    Compute steady-state distribution via power iteration.
    π^{n+1} = π^n × T,  until ||π^{n+1} − π^n|| < tol
    """
    pi = np.eye(N_STATES)[0]  # All loans start current at origination.
    for _ in range(max_iter):
        pi_new = pi @ tpm
        if np.max(np.abs(pi_new - pi)) < tol:
            return pi_new
        pi = pi_new
    return pi


# ─────────────────────────────────────────────────────────────
# Multi-step evolution
# ─────────────────────────────────────────────────────────────

def tpm_power(tpm: np.ndarray, steps: int) -> np.ndarray:
    """Return TPM^steps via repeated squaring."""
    result = np.eye(N_STATES)
    base   = tpm.copy()
    n      = steps
    while n > 0:
        if n % 2 == 1:
            result = result @ base
        base = base @ base
        n //= 2
    return result


def state_evolution(tpm: np.ndarray, initial_dist: np.ndarray, steps: int) -> np.ndarray:
    """
    Evolve initial_dist through `steps` of the TPM.

    Returns (steps+1, N_STATES) array where row t is the distribution at time t.
    """
    out = np.zeros((steps + 1, N_STATES))
    out[0] = initial_dist
    pi = initial_dist.copy()
    for t in range(1, steps + 1):
        pi = pi @ tpm
        out[t] = pi
    return out
