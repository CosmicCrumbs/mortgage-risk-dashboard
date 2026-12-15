"""
losses.py
---------
Portfolio loss estimation built on top of the Markov engine.

Expected Loss = PD × LGD × EAD

Where:
    PD  = absorption probability into Default state (from fundamental matrix B)
    LGD = Loss Given Default (user-controlled, default 35%)
    EAD = current UPB of the loan
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from scripts.markov import (
        STATES, N_STATES, TRANSIENT, ABSORBING,
        fit_tpm, fundamental_matrix, steady_state, state_evolution,
    )
except ImportError:
    from markov import (  # type: ignore
        STATES, N_STATES, TRANSIENT, ABSORBING,
        fit_tpm, fundamental_matrix, steady_state, state_evolution,
    )

SCENARIOS = {
    "Base":             1.0,
    "Adverse":          1.35,
    "Severely Adverse": 1.75,
}

DEFAULT_IDX  = 4
PREPAID_IDX  = 5
ABSORBING_ORDERED = [DEFAULT_IDX, PREPAID_IDX]   # order in B matrix


# ─────────────────────────────────────────────────────────────
# Portfolio-Level Loss
# ─────────────────────────────────────────────────────────────

def compute_expected_losses(
    panel: pd.DataFrame,
    vintage: int | None = None,
    lgd: float = 0.35,
    stress_multiplier: float = 1.0,
    snap_df: pd.DataFrame | None = None,
    tpm_and_fm: tuple | None = None,
) -> dict:
    """
    Compute expected losses using optional pre-computed snapshot and TPM/FM results for fast slider math.
    """
    if tpm_and_fm is not None:
        count_matrix, tpm, fm, ss = tpm_and_fm
    else:
        count_matrix, tpm = fit_tpm(panel, vintage=vintage, stress_multiplier=stress_multiplier)
        fm     = fundamental_matrix(tpm)
        ss     = steady_state(tpm)

    pd_by_transient = fm["B"][:, 0]   # shape (len(TRANSIENT),)

    if snap_df is not None:
        panel_snap = snap_df.copy()
    else:
        max_age = panel["loan_age"].max()
        panel_snap = panel[panel["loan_age"] == max_age].copy()
        panel_snap["ltv_bucket"] = pd.cut(
            panel_snap["ltv"],
            bins=[0, 70, 80, 90, 100],
            labels=["≤70", "70–80", "80–90", "90+"],
        )
        panel_snap["fico_bucket"] = pd.cut(
            panel_snap["fico"],
            bins=[0, 620, 660, 720, 760, 850],
            labels=["<620", "620–660", "660–720", "720–760", "760+"],
        )

    if vintage is not None:
        panel_snap = panel_snap[panel_snap["vintage"] == vintage]

    def get_pd(state_idx):
        if state_idx in ABSORBING:
            return 1.0 if state_idx == DEFAULT_IDX else 0.0
        return pd_by_transient[TRANSIENT.index(state_idx)]

    panel_snap["pd"]  = panel_snap["state_idx"].apply(get_pd)
    panel_snap["ead"] = panel_snap["current_upb"]
    panel_snap["el"]  = panel_snap["pd"] * lgd * panel_snap["ead"]

    by_cohort = (
        panel_snap.groupby("vintage", observed=True)
        .agg(
            total_upb=("ead", "sum"),
            total_el=("el", "sum"),
            avg_pd=("pd", "mean"),
            n_loans=("loan_id", "nunique"),
        )
        .reset_index()
    )
    by_cohort["el_pct"] = by_cohort["total_el"] / by_cohort["total_upb"] * 100

    by_ltv = (
        panel_snap.groupby("ltv_bucket", observed=True)
        .agg(total_el=("el", "sum"), avg_pd=("pd", "mean"), n_loans=("loan_id", "nunique"))
        .reset_index()
    )

    by_fico = (
        panel_snap.groupby("fico_bucket", observed=True)
        .agg(total_el=("el", "sum"), avg_pd=("pd", "mean"), n_loans=("loan_id", "nunique"))
        .reset_index()
    )

    total_el  = panel_snap["el"].sum()
    total_upb = panel_snap["ead"].sum()

    return {
        "tpm":              tpm,
        "count_matrix":     count_matrix,
        "fm":               fm,
        "ss":               ss,
        "by_cohort":        by_cohort,
        "by_ltv":           by_ltv,
        "by_fico":          by_fico,
        "portfolio_el":     total_el,
        "portfolio_el_pct": total_el / total_upb * 100 if total_upb > 0 else 0.0,
        "panel_snap":       panel_snap,
    }


def scenario_comparison(
    panel: pd.DataFrame,
    lgd: float = 0.35,
) -> pd.DataFrame:
    """Return a summary DataFrame comparing Base / Adverse / Severely Adverse."""
    rows = []
    for name, mult in SCENARIOS.items():
        res = compute_expected_losses(panel, lgd=lgd, stress_multiplier=mult)
        rows.append(
            {
                "Scenario":       name,
                "Stress Mult.":   mult,
                "Portfolio EL ($M)": res["portfolio_el"] / 1e6,
                "EL (% UPB)":     res["portfolio_el_pct"],
                "Avg PD (%)":     res["panel_snap"]["pd"].mean() * 100,
            }
        )
    return pd.DataFrame(rows)
