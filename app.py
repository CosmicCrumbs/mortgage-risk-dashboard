"""
app.py — MBS Risk Model Dashboard
===================================
Interactive Streamlit app for quantifying default risk in
mortgage-backed securities using a Markov Chain model fitted
via Maximum Likelihood Estimation on synthetic Fannie Mae–style
loan-performance data.
"""

import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from scripts.data_gen import generate_and_save, STATES, VINTAGE_YEARS
from scripts.markov   import fit_tpm, fundamental_matrix, steady_state, state_evolution, N_STATES
from scripts.losses   import compute_expected_losses, scenario_comparison, SCENARIOS

# ─────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MBS Risk Model Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Custom CSS — Dark Premium Theme
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1225 50%, #0a0e1a 100%);
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1635 0%, #111827 100%);
    border-right: 1px solid rgba(99, 179, 237, 0.15);
}
section[data-testid="stSidebar"] .stMarkdown h2 {
    color: #63b3ed;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.5rem;
}

/* KPI Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 1rem;
    margin-bottom: 2rem;
}
.kpi-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
    border: 1px solid rgba(99, 179, 237, 0.2);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #3b82f6, #60a5fa, #93c5fd);
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(59, 130, 246, 0.2);
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94a3b8;
    margin-bottom: 0.5rem;
}
.kpi-value {
    font-size: 1.65rem;
    font-weight: 700;
    color: #e2e8f0;
    line-height: 1.1;
    font-family: 'JetBrains Mono', monospace;
}
.kpi-sub {
    font-size: 0.72rem;
    color: #64748b;
    margin-top: 0.25rem;
}
.kpi-danger .kpi-value  { color: #f87171; }
.kpi-warning .kpi-value { color: #fbbf24; }
.kpi-good .kpi-value    { color: #34d399; }
.kpi-blue .kpi-value    { color: #60a5fa; }

/* Section headers */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin: 2rem 0 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(99, 179, 237, 0.15);
}
.section-header h2 {
    font-size: 1.1rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0;
}
.section-badge {
    background: rgba(59, 130, 246, 0.15);
    color: #60a5fa;
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    padding: 0.2rem 0.6rem;
    border-radius: 20px;
    border: 1px solid rgba(59, 130, 246, 0.3);
}

/* Hero header */
.hero {
    background: linear-gradient(135deg, rgba(30,41,59,0.8) 0%, rgba(15,23,42,0.9) 100%);
    border: 1px solid rgba(99, 179, 237, 0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: '';
    position: absolute;
    top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(59,130,246,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 1.9rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e2e8f0 0%, #93c5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 0 0.4rem;
}
.hero p {
    color: #94a3b8;
    font-size: 0.9rem;
    margin: 0;
    max-width: 700px;
}

/* Scenario badges */
.scenario-base     { color: #34d399; }
.scenario-adverse  { color: #fbbf24; }
.scenario-severe   { color: #f87171; }

/* Info box */
.info-box {
    background: rgba(59, 130, 246, 0.08);
    border: 1px solid rgba(59, 130, 246, 0.25);
    border-radius: 8px;
    padding: 0.75rem 1rem;
    font-size: 0.8rem;
    color: #93c5fd;
    margin-bottom: 1rem;
}

/* Metrics row */
.stMetric {
    background: rgba(30, 41, 59, 0.6);
    border: 1px solid rgba(99,179,237,0.15);
    border-radius: 10px;
    padding: 0.75rem !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# Plotly theme helpers
# ─────────────────────────────────────────────────────────────
PLOT_BG   = "#0a0e1a"
GRID_CLR  = "rgba(99,179,237,0.08)"
TEXT_CLR  = "#94a3b8"
TITLE_CLR = "#e2e8f0"

PALETTE = {
    "Current":   "#3b82f6",
    "30-59 DPD": "#f59e0b",
    "60-89 DPD": "#f97316",
    "90+ DPD":   "#ef4444",
    "Default":   "#dc2626",
    "Prepaid":   "#10b981",
}
PALETTE_LIST = list(PALETTE.values())

BASE_LAYOUT = dict(
    paper_bgcolor=PLOT_BG,
    plot_bgcolor=PLOT_BG,
    font=dict(family="Inter, sans-serif", color=TEXT_CLR, size=12),
    margin=dict(t=50, b=40, l=60, r=30),
    hoverlabel=dict(
        bgcolor="rgba(15,23,42,0.95)",
        bordercolor="rgba(99,179,237,0.3)",
        font=dict(color="#e2e8f0", size=12),
    ),
)

def _apply_base(fig, title="", height=400):
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=title, font=dict(color=TITLE_CLR, size=14, weight=700), x=0.01),
        height=height,
        xaxis=dict(gridcolor=GRID_CLR, zerolinecolor=GRID_CLR, tickfont=dict(color=TEXT_CLR)),
        yaxis=dict(gridcolor=GRID_CLR, zerolinecolor=GRID_CLR, tickfont=dict(color=TEXT_CLR)),
    )
    return fig


# ─────────────────────────────────────────────────────────────
# Data loading & cached heavy computations
# ─────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent / "data" / "synthetic_loans.parquet"

@st.cache_data(show_spinner="⚙️ Loading loan panel data…")
def load_data():
    if not DATA_PATH.exists():
        generate_and_save(str(DATA_PATH))
    return pd.read_parquet(DATA_PATH)

@st.cache_data(show_spinner=False)
def get_latest_snapshot(panel: pd.DataFrame):
    """Cache the latest loan age snapshot and pre-computed buckets."""
    max_age = panel["loan_age"].max()
    snap = panel[panel["loan_age"] == max_age].copy()
    snap["ltv_bucket"] = pd.cut(
        snap["ltv"],
        bins=[0, 70, 80, 90, 100],
        labels=["≤70", "70–80", "80–90", "90+"],
    )
    snap["fico_bucket"] = pd.cut(
        snap["fico"],
        bins=[0, 620, 660, 720, 760, 850],
        labels=["<620", "620–660", "660–720", "720–760", "760+"],
    )
    return snap

@st.cache_data(show_spinner=False)
def get_cached_tpm_and_fm(panel: pd.DataFrame, vintage: int | None, stress_multiplier: float):
    """Cache TPM fitting, fundamental matrix, and steady state calculation."""
    count_matrix, tpm = fit_tpm(panel, vintage=vintage, stress_multiplier=stress_multiplier)
    fm = fundamental_matrix(tpm)
    ss = steady_state(tpm)
    return count_matrix, tpm, fm, ss

@st.cache_data(show_spinner=False)
def get_cached_scenario_comparison(panel: pd.DataFrame, lgd: float):
    """Cache stress scenario comparison calculation."""
    return scenario_comparison(panel, lgd=lgd)


# ─────────────────────────────────────────────────────────────
# Chart builders
# ─────────────────────────────────────────────────────────────

def build_heatmap(tpm: np.ndarray, title: str) -> go.Figure:
    text_vals = [[f"{v:.3f}" for v in row] for row in tpm]
    colors = [
        [0.0, "rgba(15,23,42,0.9)"],
        [0.3, "rgba(30,58,138,0.8)"],
        [0.6, "rgba(59,130,246,0.85)"],
        [1.0, "rgba(239,68,68,0.9)"],
    ]
    fig = go.Figure(go.Heatmap(
        z=tpm,
        x=STATES, y=STATES,
        text=text_vals,
        texttemplate="%{text}",
        textfont=dict(size=11, color="#e2e8f0"),
        colorscale=colors,
        showscale=True,
        colorbar=dict(
            tickfont=dict(color=TEXT_CLR),
            title=dict(text="Prob.", font=dict(color=TEXT_CLR)),
            bgcolor=PLOT_BG,
        ),
        hoverongaps=False,
    ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=title, font=dict(color=TITLE_CLR, size=14, weight=700)),
        height=480,
        xaxis=dict(title="To State", tickfont=dict(color=TEXT_CLR, size=10), side="bottom"),
        yaxis=dict(title="From State", tickfont=dict(color=TEXT_CLR, size=10), autorange="reversed"),
    )
    return fig


def build_sankey(tpm: np.ndarray, vintage_label: str) -> go.Figure:
    threshold = 0.01
    labels = STATES + [f"{s} (t+1)" for s in STATES]
    sources, targets, values, link_colors = [], [], [], []

    state_colors = list(PALETTE.values())

    for i in range(N_STATES):
        for j in range(N_STATES):
            if tpm[i, j] > threshold:
                sources.append(i)
                targets.append(N_STATES + j)
                values.append(tpm[i, j])
                link_colors.append(state_colors[i].replace(")", ", 0.45)").replace("rgb", "rgba").replace("#", ""))

    # Convert hex colors to rgba for link_colors
    def hex_to_rgba(hex_color, alpha=0.45):
        hex_color = hex_color.lstrip("#")
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    link_colors_clean = [hex_to_rgba(list(PALETTE.values())[s]) for s in sources]
    node_colors = state_colors * 2

    fig = go.Figure(go.Sankey(
        node=dict(
            pad=16, thickness=18,
            line=dict(color="rgba(99,179,237,0.2)", width=0.5),
            label=labels,
            color=node_colors,
            hoverlabel=dict(font=dict(color="#e2e8f0")),
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color=link_colors_clean,
        ),
    ))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text=f"Loan State Flow — {vintage_label}",
            font=dict(color=TITLE_CLR, size=14, weight=700),
        ),
        height=500,
    )
    return fig


def build_steady_state_chart(results_by_vintage: dict) -> go.Figure:
    fig = go.Figure()
    for vintage, res in results_by_vintage.items():
        ss = res["ss"]
        fig.add_trace(go.Bar(
            name=str(vintage),
            x=STATES,
            y=ss,
            text=[f"{v:.3f}" for v in ss],
            textposition="outside",
            textfont=dict(size=10),
        ))
    _apply_base(fig, "Steady-State Distribution by Vintage Cohort", height=430)
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Probability", tickformat=".2%", gridcolor=GRID_CLR, zerolinecolor=GRID_CLR),
        legend=dict(
            bgcolor="rgba(15,23,42,0.8)",
            bordercolor="rgba(99,179,237,0.2)",
            font=dict(color=TEXT_CLR),
            title=dict(text="Vintage", font=dict(color=TEXT_CLR)),
        ),
        colorway=px.colors.sequential.Blues_r[:5] + px.colors.sequential.Oranges[:3],
    )
    return fig


def build_loss_by_cohort(by_cohort: pd.DataFrame) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=by_cohort["vintage"].astype(str),
        y=by_cohort["total_el"] / 1e6,
        name="Expected Loss ($M)",
        marker_color="#3b82f6",
        marker_line=dict(color="rgba(99,179,237,0.3)", width=1),
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=by_cohort["vintage"].astype(str),
        y=by_cohort["el_pct"],
        name="EL % of UPB",
        mode="lines+markers",
        line=dict(color="#f59e0b", width=2),
        marker=dict(size=7, color="#f59e0b"),
    ), secondary_y=True)
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Expected Loss by Vintage Cohort", font=dict(color=TITLE_CLR, size=14, weight=700)),
        height=420,
        legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor="rgba(99,179,237,0.2)", font=dict(color=TEXT_CLR)),
        xaxis=dict(title="Vintage Year", tickfont=dict(color=TEXT_CLR), gridcolor=GRID_CLR),
    )
    fig.update_yaxes(title_text="Expected Loss ($M)", tickfont=dict(color=TEXT_CLR), gridcolor=GRID_CLR, secondary_y=False)
    fig.update_yaxes(title_text="EL % of UPB", tickformat=".2f", ticksuffix="%", tickfont=dict(color="#f59e0b"), secondary_y=True)
    return fig


def build_loss_by_ltv(by_ltv: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=by_ltv["ltv_bucket"].astype(str),
        y=by_ltv["total_el"] / 1e6,
        marker=dict(
            color=by_ltv["avg_pd"],
            colorscale=[[0, "#3b82f6"], [0.5, "#f59e0b"], [1, "#ef4444"]],
            colorbar=dict(
                title=dict(text="Avg PD", font=dict(color=TEXT_CLR)),
                tickformat=".1%",
                tickfont=dict(color=TEXT_CLR),
            ),
            showscale=True,
        ),
        text=[f"${v:.1f}M" for v in by_ltv["total_el"] / 1e6],
        textposition="outside",
        textfont=dict(color=TEXT_CLR, size=11),
    ))
    _apply_base(fig, "Expected Loss by LTV Bucket", height=380)
    fig.update_layout(xaxis_title="LTV Bucket", yaxis_title="Expected Loss ($M)")
    return fig


def build_loss_by_fico(by_fico: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=by_fico["fico_bucket"].astype(str),
        y=by_fico["total_el"] / 1e6,
        marker=dict(
            color=by_fico["avg_pd"],
            colorscale=[[0, "#10b981"], [0.5, "#f59e0b"], [1, "#ef4444"]],
            colorbar=dict(
                title=dict(text="Avg PD", font=dict(color=TEXT_CLR)),
                tickformat=".1%",
                tickfont=dict(color=TEXT_CLR),
            ),
            showscale=True,
        ),
        text=[f"${v:.1f}M" for v in by_fico["total_el"] / 1e6],
        textposition="outside",
        textfont=dict(color=TEXT_CLR, size=11),
    ))
    _apply_base(fig, "Expected Loss by FICO Bucket", height=380)
    fig.update_layout(xaxis_title="FICO Bucket", yaxis_title="Expected Loss ($M)")
    return fig


def build_scenario_chart(scen_df: pd.DataFrame) -> go.Figure:
    colors = {"Base": "#34d399", "Adverse": "#fbbf24", "Severely Adverse": "#f87171"}
    fig = go.Figure()
    for _, row in scen_df.iterrows():
        fig.add_trace(go.Bar(
            x=[row["Scenario"]],
            y=[row["Portfolio EL ($M)"]],
            name=row["Scenario"],
            marker_color=colors.get(row["Scenario"], "#60a5fa"),
            text=[f"${row['Portfolio EL ($M)']:.1f}M"],
            textposition="outside",
            textfont=dict(color=TEXT_CLR, size=12),
        ))
    _apply_base(fig, "Portfolio Expected Loss — Stress Scenarios", height=380)
    fig.update_layout(
        showlegend=False,
        yaxis_title="Portfolio EL ($M)",
        xaxis_title="Scenario",
        bargap=0.35,
    )
    return fig


def build_evolution_chart(tpm: np.ndarray, steps: int = 36) -> go.Figure:
    init = np.zeros(N_STATES)
    init[0] = 1.0  # start all Current
    evol = state_evolution(tpm, init, steps)
    months = list(range(steps + 1))
    fig = go.Figure()
    for i, state in enumerate(STATES):
        fig.add_trace(go.Scatter(
            x=months, y=evol[:, i],
            name=state,
            mode="lines",
            line=dict(color=PALETTE[state], width=2),
            fill="tozeroy" if i == 0 else None,
            fillcolor="rgba(59,130,246,0.05)" if i == 0 else None,
            stackgroup="one" if i < 4 else None,
        ))
    _apply_base(fig, "Portfolio State Distribution Over Time (starting 100% Current)", height=430)
    fig.update_layout(
        yaxis=dict(title="Proportion", tickformat=".0%", gridcolor=GRID_CLR),
        xaxis=dict(title="Month", gridcolor=GRID_CLR),
        legend=dict(bgcolor="rgba(15,23,42,0.8)", bordercolor="rgba(99,179,237,0.2)", font=dict(color=TEXT_CLR)),
    )
    return fig


def build_absorption_chart(fm: dict) -> go.Figure:
    """Bar chart of expected steps to absorption per transient state."""
    from scripts.markov import TRANSIENT
    transient_names = [STATES[i] for i in TRANSIENT]
    steps_to_abs = fm["t"]
    pd_vals = fm["B"][:, 0]  # PD (prob absorb into Default)

    fig = make_subplots(rows=1, cols=2, subplot_titles=["Expected Steps to Absorption", "Absorption into Default (PD)"])
    fig.add_trace(go.Bar(
        x=transient_names, y=steps_to_abs,
        marker_color=["#3b82f6", "#f59e0b", "#f97316", "#ef4444"],
        text=[f"{v:.1f}" for v in steps_to_abs],
        textposition="outside", textfont=dict(color=TEXT_CLR),
        showlegend=False,
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=transient_names, y=pd_vals,
        marker_color=["#3b82f6", "#f59e0b", "#f97316", "#ef4444"],
        text=[f"{v:.1%}" for v in pd_vals],
        textposition="outside", textfont=dict(color=TEXT_CLR),
        showlegend=False,
    ), row=1, col=2)

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Absorbing State Analysis — Fundamental Matrix", font=dict(color=TITLE_CLR, size=14, weight=700)),
        height=400,
    )
    for axis in ["xaxis", "xaxis2"]:
        fig.update_layout(**{axis: dict(tickfont=dict(color=TEXT_CLR), gridcolor=GRID_CLR)})
    for axis in ["yaxis", "yaxis2"]:
        fig.update_layout(**{axis: dict(tickfont=dict(color=TEXT_CLR), gridcolor=GRID_CLR)})
    for ann in fig.layout.annotations:
        ann.font.color = TEXT_CLR
    return fig


# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding: 1rem 0 1.5rem;">
            <div style="font-size:2rem;">📊</div>
            <div style="font-size:1rem; font-weight:700; color:#e2e8f0;">MBS Risk Dashboard</div>
            <div style="font-size:0.7rem; color:#64748b; margin-top:0.2rem;">Markov Chain · MLE · Default Risk</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("## Filters")
        cohort_filter = st.selectbox(
            "Vintage Cohort",
            options=["All Cohorts"] + [str(v) for v in VINTAGE_YEARS],
            index=0,
        )
        vintage = None if cohort_filter == "All Cohorts" else int(cohort_filter)

        st.markdown("## Model Parameters")
        lgd = st.slider("Loss Given Default (LGD)", min_value=0.10, max_value=0.70, value=0.35, step=0.01,
                        format="%.0f%%", help="Industry standard: ~35%. Adjust to reflect collateral recovery assumptions.")
        lgd_val = lgd

        st.markdown("## Stress Test")
        scenario = st.selectbox("Scenario", options=list(SCENARIOS.keys()), index=0)
        stress_mult = SCENARIOS[scenario]

        st.markdown("## Evolution Horizon")
        evol_months = st.slider("Projection (months)", 12, 60, 36, 6)

        st.divider()
        st.markdown("""
        <div style="font-size:0.7rem; color:#475569; line-height:1.6;">
        <b style="color:#64748b;">Model Notes</b><br/>
        • TPM fitted via MLE on synthetic Fannie Mae–style data<br/>
        • Absorbing states: Default & Prepaid<br/>
        • Fundamental matrix N = (I−Q)⁻¹<br/>
        • Steady-state via power iteration<br/>
        • 5 vintage cohorts: 2018–2022<br/>
        • 50,000 simulated loans
        </div>
        """, unsafe_allow_html=True)

    return vintage, lgd_val, stress_mult, scenario, evol_months


# ─────────────────────────────────────────────────────────────
# Main App
# ─────────────────────────────────────────────────────────────

def main():
    vintage, lgd, stress_mult, scenario, evol_months = render_sidebar()

    # Load data (cached)
    panel = load_data()
    snap_df = get_latest_snapshot(panel)

    # Compute results using cached heavy math
    tpm_and_fm = get_cached_tpm_and_fm(panel, vintage, stress_mult)
    res = compute_expected_losses(
        panel,
        vintage=vintage,
        lgd=lgd,
        stress_multiplier=stress_mult,
        snap_df=snap_df,
        tpm_and_fm=tpm_and_fm,
    )
    tpm = res["tpm"]
    fm  = res["fm"]
    ss  = res["ss"]

    # Pre-compute per-vintage results for steady-state chart using cached TPM
    results_by_vintage = {}
    for v in VINTAGE_YEARS:
        _, tpm_v, fm_v, ss_v = get_cached_tpm_and_fm(panel, v, stress_mult)
        results_by_vintage[v] = {
            "ss":  ss_v,
            "tpm": tpm_v,
            "fm":  fm_v,
        }

    # ── Hero ──────────────────────────────────────────────────
    cohort_label = f"Vintage {vintage}" if vintage else "All Cohorts (2018–2022)"
    st.markdown(f"""
    <div class="hero">
        <h1>MBS Default Risk Model</h1>
        <p>
            Markov Chain transition analysis on synthetic mortgage loan data.
            Transition matrices fitted via Maximum Likelihood Estimation.
            Viewing: <strong style="color:#60a5fa">{cohort_label}</strong> |
            Scenario: <strong style="color:{'#34d399' if scenario=='Base' else '#fbbf24' if scenario=='Adverse' else '#f87171'}">{scenario}</strong> |
            LGD: <strong style="color:#a78bfa">{lgd:.0%}</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI Cards ─────────────────────────────────────────────
    snap = res["panel_snap"]
    total_loans  = int(snap["loan_id"].nunique())
    avg_ltv      = snap["ltv"].mean()
    avg_fico     = snap["fico"].mean()
    delinq_rate  = (snap["state_idx"].isin([1, 2, 3])).mean() * 100
    total_el     = res["portfolio_el"] / 1e6
    el_pct       = res["portfolio_el_pct"]
    total_upb    = snap["ead"].sum() / 1e9

    delinq_class = "kpi-danger" if delinq_rate > 5 else "kpi-warning" if delinq_rate > 2 else "kpi-good"
    el_class     = "kpi-danger" if el_pct > 3 else "kpi-warning" if el_pct > 1.5 else "kpi-good"

    st.markdown(f"""
    <div class="kpi-grid">
        <div class="kpi-card kpi-blue">
            <div class="kpi-label">Active Loans</div>
            <div class="kpi-value">{total_loans:,}</div>
            <div class="kpi-sub">Snapshot at max loan age</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Total UPB</div>
            <div class="kpi-value">${total_upb:.1f}B</div>
            <div class="kpi-sub">Unpaid principal balance</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Avg LTV</div>
            <div class="kpi-value">{avg_ltv:.1f}%</div>
            <div class="kpi-sub">Loan-to-Value ratio</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Avg FICO</div>
            <div class="kpi-value">{avg_fico:.0f}</div>
            <div class="kpi-sub">Credit score</div>
        </div>
        <div class="kpi-card {delinq_class}">
            <div class="kpi-label">Delinquency Rate</div>
            <div class="kpi-value">{delinq_rate:.2f}%</div>
            <div class="kpi-sub">30+ DPD loans</div>
        </div>
    </div>
    <div class="kpi-grid" style="grid-template-columns: repeat(3, 1fr);">
        <div class="kpi-card {el_class}">
            <div class="kpi-label">Expected Loss</div>
            <div class="kpi-value">${total_el:.1f}M</div>
            <div class="kpi-sub">{el_pct:.2f}% of UPB · LGD={lgd:.0%} · {scenario}</div>
        </div>
        <div class="kpi-card kpi-blue">
            <div class="kpi-label">Avg Default PD</div>
            <div class="kpi-value">{snap['pd'].mean()*100:.2f}%</div>
            <div class="kpi-sub">From fundamental matrix B</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Steady-State Default</div>
            <div class="kpi-value">{ss[4]*100:.2f}%</div>
            <div class="kpi-sub">Long-run equilibrium probability</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Tab navigation ────────────────────────────────────────
    tabs = st.tabs([
        "🔲 Transition Matrix",
        "🌊 State Flow",
        "📈 Steady-State",
        "💰 Loss Estimates",
        "⚠️ Stress Testing",
        "⏱️ Time Evolution",
        "🔬 Absorbing States",
        "📋 Loan Explorer",
    ])

    # Tab 0 — Transition Matrix
    with tabs[0]:
        st.markdown("""
        <div class="section-header">
            <h2>Transition Probability Matrix (MLE)</h2>
            <span class="section-badge">MLE Fitted</span>
        </div>
        <div class="info-box">
            Each cell T[i,j] is the MLE estimate of the probability of transitioning from state i (row) to state j (column) in one month.
            Absorbing states (Default, Prepaid) have self-transition probability = 1.0.
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(
                build_heatmap(tpm, f"Transition Probability Matrix — {cohort_label}"),
                width="stretch",
            )
        with col2:
            st.markdown("**Row-normalised TPM**")
            tpm_df = pd.DataFrame(tpm, index=STATES, columns=STATES)
            st.dataframe(
                tpm_df.style
                    .format("{:.4f}")
                    .background_gradient(cmap="RdYlGn_r", axis=None, vmin=0, vmax=1),
                width="stretch",
                height=350,
            )
            st.caption("Row sums = 1.0 (verified)")
            row_sums = tpm.sum(axis=1)
            st.dataframe(
                pd.DataFrame({"State": STATES, "Row Sum": row_sums})
                    .style.format({"Row Sum": "{:.6f}"}),
                width="stretch",
                height=260,
            )

    # Tab 1 — State Flow (Sankey)
    with tabs[1]:
        st.markdown("""
        <div class="section-header">
            <h2>Loan State Flow — Sankey Diagram</h2>
            <span class="section-badge">Flow Viz</span>
        </div>
        <div class="info-box">
            Width of each link is proportional to the one-month transition probability. Only links >1% are shown.
        </div>
        """, unsafe_allow_html=True)

        sankey_vintage = st.selectbox(
            "Sankey cohort",
            options=[str(v) for v in VINTAGE_YEARS],
            index=0,
            key="sankey_vintage",
        )
        _, tpm_s, _, _ = get_cached_tpm_and_fm(panel, int(sankey_vintage), stress_mult)
        st.plotly_chart(build_sankey(tpm_s, f"Vintage {sankey_vintage}"), width="stretch")

    # Tab 2 — Steady State
    with tabs[2]:
        st.markdown("""
        <div class="section-header">
            <h2>Steady-State Distribution</h2>
            <span class="section-badge">Power Iteration</span>
        </div>
        <div class="info-box">
            Long-run equilibrium distribution π where π = π·T. Computed from an initial portfolio of current loans.
            In the presence of absorbing states, all probability mass eventually concentrates on Default + Prepaid.
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_steady_state_chart(results_by_vintage), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Steady-State Probabilities (selected cohort/all)**")
            ss_df = pd.DataFrame({"State": STATES, "Probability": ss, "Percentage": ss * 100})
            st.dataframe(
                ss_df.style.format({"Probability": "{:.6f}", "Percentage": "{:.3f}%"}),
                width="stretch", height=280,
            )
        with col2:
            st.markdown("**Interpretation**")
            st.markdown(f"""
            - **Default** long-run: `{ss[4]:.4f}` ({ss[4]*100:.2f}%)
            - **Prepaid** long-run: `{ss[5]:.4f}` ({ss[5]*100:.2f}%)
            - **Current** long-run: `{ss[0]:.4f}` ({ss[0]*100:.2f}%)

            The steady-state confirms that under the fitted dynamics,
            approximately **{ss[4]*100:.1f}%** of the portfolio eventually defaults
            and **{ss[5]*100:.1f}%** prepays, reflecting the absorbing structure
            of the Markov chain.
            """)

    # Tab 3 — Loss Estimates
    with tabs[3]:
        st.markdown("""
        <div class="section-header">
            <h2>Expected Loss Estimates</h2>
            <span class="section-badge">EL = PD × LGD × EAD</span>
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_loss_by_cohort(res["by_cohort"]), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(build_loss_by_ltv(res["by_ltv"]), width="stretch")
        with col2:
            st.plotly_chart(build_loss_by_fico(res["by_fico"]), width="stretch")

        st.markdown("**Loss Summary Table**")
        loss_table = res["by_cohort"].copy()
        loss_table["total_el"] = loss_table["total_el"] / 1e6
        loss_table["total_upb"] = loss_table["total_upb"] / 1e9
        loss_table.columns = ["Vintage", "UPB ($B)", "EL ($M)", "Avg PD", "# Loans", "EL % UPB"]
        st.dataframe(
            loss_table.style.format({
                "UPB ($B)": "{:.2f}",
                "EL ($M)":  "{:.2f}",
                "Avg PD":   "{:.4f}",
                "EL % UPB": "{:.2f}%",
            }),
            width="stretch",
        )

    # Tab 4 — Stress Testing
    with tabs[4]:
        st.markdown("""
        <div class="section-header">
            <h2>Stress Scenario Analysis</h2>
            <span class="section-badge">Base / Adverse / Severe</span>
        </div>
        <div class="info-box">
            Each stress scenario multiplies the transition probabilities into worse delinquency states, then re-normalises.
            Adverse = ×1.35 stress, Severely Adverse = ×1.75 stress on bad-state transitions.
        </div>
        """, unsafe_allow_html=True)

        with st.spinner("Running stress scenarios…"):
            scen_df = get_cached_scenario_comparison(panel, lgd=lgd)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.plotly_chart(build_scenario_chart(scen_df), width="stretch")
        with col2:
            st.markdown("**Scenario Comparison**")
            st.dataframe(
                scen_df.style.format({
                    "Stress Mult.":        "{:.2f}×",
                    "Portfolio EL ($M)":   "${:.1f}M",
                    "EL (% UPB)":          "{:.2f}%",
                    "Avg PD (%)":          "{:.2f}%",
                }),
                width="stretch", height=200,
            )
            base_el  = scen_df[scen_df["Scenario"] == "Base"]["Portfolio EL ($M)"].values[0]
            adv_el   = scen_df[scen_df["Scenario"] == "Adverse"]["Portfolio EL ($M)"].values[0]
            sev_el   = scen_df[scen_df["Scenario"] == "Severely Adverse"]["Portfolio EL ($M)"].values[0]
            st.markdown(f"""
            **Adverse uplift:** +${adv_el - base_el:.1f}M ({(adv_el/base_el-1)*100:.0f}% above Base)

            **Severe uplift:** +${sev_el - base_el:.1f}M ({(sev_el/base_el-1)*100:.0f}% above Base)
            """)

    # Tab 5 — Time Evolution
    with tabs[5]:
        st.markdown("""
        <div class="section-header">
            <h2>Portfolio State Evolution</h2>
            <span class="section-badge">Multi-Step TPM</span>
        </div>
        <div class="info-box">
            Starting from a 100% Current portfolio, this chart shows how the state distribution evolves
            month-by-month under the fitted transition dynamics (T^n applied iteratively).
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_evolution_chart(tpm, steps=evol_months), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**Distribution at month {evol_months}**")
            init = np.zeros(N_STATES)
            init[0] = 1.0
            final_dist = init
            for _ in range(evol_months):
                final_dist = final_dist @ tpm
            evo_df = pd.DataFrame({"State": STATES, "Probability": final_dist})
            st.dataframe(evo_df.style.format({"Probability": "{:.4f}"}), width="stretch")
        with col2:
            st.markdown("**Key Observations**")
            default_at_end = final_dist[4]
            prepaid_at_end = final_dist[5]
            st.markdown(f"""
            After **{evol_months} months** under the fitted TPM:
            - **{default_at_end*100:.1f}%** of loans have defaulted
            - **{prepaid_at_end*100:.1f}%** of loans have prepaid
            - **{final_dist[0]*100:.1f}%** remain current
            - Remaining delinquent: **{(final_dist[1]+final_dist[2]+final_dist[3])*100:.1f}%**
            """)

    # Tab 6 — Absorbing States
    with tabs[6]:
        st.markdown("""
        <div class="section-header">
            <h2>Absorbing State Analysis</h2>
            <span class="section-badge">Fundamental Matrix N = (I−Q)⁻¹</span>
        </div>
        <div class="info-box">
            The fundamental matrix N[i,j] gives the expected number of times a loan visits transient state j
            before absorption, given it starts in transient state i. B = N×R gives absorption probabilities.
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(build_absorption_chart(fm), width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            from scripts.markov import TRANSIENT
            transient_names = [STATES[i] for i in TRANSIENT]
            st.markdown("**Fundamental Matrix N**")
            n_df = pd.DataFrame(fm["N"], index=transient_names, columns=transient_names)
            st.dataframe(n_df.style.format("{:.3f}").background_gradient(cmap="Blues"), width="stretch")
        with col2:
            st.markdown("**Absorption Probabilities B = N×R**")
            abs_states = ["Default", "Prepaid"]
            b_df = pd.DataFrame(fm["B"], index=transient_names, columns=abs_states)
            st.dataframe(
                b_df.style.format("{:.4f}").background_gradient(cmap="RdYlGn_r", axis=None),
                width="stretch",
            )
            st.caption("Each row sums to 1.0 (all transient loans eventually reach an absorbing state)")

    # Tab 7 — Loan Explorer
    with tabs[7]:
        st.markdown("""
        <div class="section-header">
            <h2>Loan-Level Explorer</h2>
            <span class="section-badge">Synthetic Panel</span>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            state_filter = st.multiselect("Filter by State", STATES, default=STATES[:4])
        with col2:
            fico_range = st.slider("FICO Range", 580, 800, (580, 800))
        with col3:
            ltv_range  = st.slider("LTV Range", 60, 100, (60, 100))

        display = snap.copy()
        if state_filter:
            display = display[display["state"].isin(state_filter)]
        display = display[
            (display["fico"] >= fico_range[0]) &
            (display["fico"] <= fico_range[1]) &
            (display["ltv"]  >= ltv_range[0])  &
            (display["ltv"]  <= ltv_range[1])
        ]

        st.caption(f"Showing {len(display):,} loans")
        cols_show = ["loan_id", "vintage", "state", "fico", "ltv", "rate", "current_upb", "pd", "el"]
        st.dataframe(
            display[cols_show]
                .rename(columns={"loan_id": "Loan ID", "current_upb": "Current UPB ($)", "pd": "PD", "el": "EL ($)"})
                .style.format({
                    "Current UPB ($)": "${:,.0f}",
                    "EL ($)":          "${:,.0f}",
                    "PD":              "{:.4f}",
                    "ltv":             "{:.1f}%",
                    "rate":            "{:.2f}%",
                })
                .background_gradient(subset=["PD"], cmap="RdYlGn_r"),
            width="stretch",
            height=420,
        )


if __name__ == "__main__":
    main()
