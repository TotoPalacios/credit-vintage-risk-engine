from pathlib import Path
import re
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.scorecard import evaluate_scorecard_metrics
from src.simulator import (
    find_optimal_cutoff,
    load_portfolio_economics,
    simulate_policy,
    summarize_deciles,
)

DB_PATH = Path("data/processed/credit_risk.duckdb")

# Brand and dark-mode chart palette constants
CARP_RED = "#E2211C"
PROFIT_GREEN = "#6AA746"
SKY_BLUE = "#74ACDF"
NAVY_BLUE = "#232D4F"
CRISP_WHITE = "#E2E8F0"
DARK_BG = "#0E1117"
DARK_CARD = "#161B22"
DARK_BORDER = "#21201D"

PRICING_TIER_LABELS = {
    "1_Low_APR_Tier": "Low APR Tier",
    "2_Mid_APR_Tier": "Mid APR Tier",
    "3_High_APR_Tier": "High APR Tier",
}
PRICING_TIER_ORDER = ["Low APR Tier", "Mid APR Tier", "High APR Tier"]
PRICING_TIER_COLORS = {
    "Low APR Tier": SKY_BLUE,
    "Mid APR Tier": CRISP_WHITE,
    "High APR Tier": CARP_RED,
}

CONTRACT_TYPE_LABELS = {
    "Cash loans": "Cash Loans",
    "Consumer loans": "Consumer Loans",
}

DPD_STATUS_LABELS = {
    "0_Current": "Current",
    "1_DPD_1_30": "DPD 1-30",
    "2_DPD_31_60": "DPD 31-60",
    "3_DPD_61_90": "DPD 61-90",
    "4_Default_90Plus": "Default 90+",
    "5_Paid_Off": "Paid Off",
}
DPD_STATUS_ORDER = [
    "Current",
    "DPD 1-30",
    "DPD 31-60",
    "DPD 61-90",
    "Default 90+",
    "Paid Off",
]


def format_display_label(value: str) -> str:
    cleaned = re.sub(r"^\d+_", "", str(value))
    cleaned = cleaned.replace("_", " ").replace("\u2014", "-").replace("\u2013", "-")
    return cleaned.strip()


def apply_custom_theme() -> None:
    st.markdown(
        f"""
        <style>
            /* Top and bottom Sky Blue stripes */
            [data-testid="stDecoration"] {{
                background: {SKY_BLUE} !important;
                height: 6px !important;
            }}
            header[data-testid="stHeader"] {{
                border-top: 6px solid {SKY_BLUE} !important;
                background-color: {DARK_BG} !important;
            }}
            body::after {{
                content: "";
                position: fixed;
                left: 0;
                bottom: 0;
                width: 100%;
                height: 6px;
                background-color: {SKY_BLUE};
                z-index: 999999;
                pointer-events: none;
            }}

            /* CARP Red highlights replacing default Streamlit red */
            button[data-baseweb="tab"][aria-selected="true"] {{
                color: {CARP_RED} !important;
                border-bottom-color: {CARP_RED} !important;
            }}
            button[data-baseweb="tab"]:hover {{
                color: {CARP_RED} !important;
            }}
            [data-baseweb="tab-highlight"] {{
                background-color: {CARP_RED} !important;
            }}
            div[data-baseweb="slider"] div[role="slider"] {{
                background-color: {CARP_RED} !important;
                border-color: {CARP_RED} !important;
            }}
            div[data-testid="stThumbValue"] {{
                color: {CARP_RED} !important;
            }}
            div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {{
                border-color: {CARP_RED} !important;
            }}
            div[role="radiogroup"] label[data-baseweb="radio"] input:checked + div {{
                background-color: {CARP_RED} !important;
                border-color: {CARP_RED} !important;
            }}

            /* Uniform KPI card row alignment, height, margins, and spacing */
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
                align-items: stretch !important;
                gap: 1rem !important;
                margin-top: 0.25rem !important;
                margin-bottom: 0.75rem !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="column"],
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) > [data-testid="stColumn"] {{
                display: flex !important;
                flex-direction: column !important;
            }}
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stVerticalBlock"],
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stVerticalBlockBorderWrapper"],
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) [data-testid="stElementContainer"],
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) .stMetric {{
                flex: 1 1 auto !important;
                display: flex !important;
                flex-direction: column !important;
                height: 100% !important;
                margin-top: 0 !important;
                margin-bottom: 0 !important;
            }}

            /* Dark borders and outlines (#21201D) */
            [data-testid="stSidebar"] {{
                background-color: {DARK_CARD} !important;
                border-right: 1px solid {DARK_BORDER} !important;
            }}
            [data-testid="stMetric"] {{
                background-color: {DARK_CARD} !important;
                border: 1px solid {DARK_BORDER} !important;
                border-radius: 6px !important;
                padding: 12px 16px !important;
                margin-top: 0 !important;
                margin-bottom: 0 !important;
                height: 100% !important;
                min-height: 108px !important;
                display: flex !important;
                flex-direction: column !important;
                justify-content: flex-start !important;
                box-sizing: border-box !important;
            }}
            div[data-baseweb="select"] > div {{
                border-color: {DARK_BORDER} !important;
            }}
            div[data-baseweb="select"] > div:focus-within {{
                border-color: {DARK_BORDER} !important;
                box-shadow: 0 0 0 1px {DARK_BORDER} !important;
            }}
            [data-baseweb="tab-list"] {{
                border-bottom-color: {DARK_BORDER} !important;
            }}
            [data-testid="stDataFrame"] {{
                border: 1px solid {DARK_BORDER} !important;
                border-radius: 6px !important;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Credit Vintage & Risk Pricing Engine",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(ttl=600)
def load_vintage_data() -> pd.DataFrame:
    query = """
    SELECT
        contract_type,
        pricing_tier,
        mob,
        SUM(originated_loans) AS originated_loans,
        SUM(originated_principal) AS originated_principal,
        SUM(ever_30dpd_loans) AS ever_30dpd_loans,
        SUM(defaulted_loans) AS defaulted_loans,
        ROUND(100.0 * SUM(ever_30dpd_loans) / NULLIF(SUM(originated_loans), 0), 3) AS cum_30dpd_pct,
        ROUND(100.0 * SUM(defaulted_loans) / NULLIF(SUM(originated_loans), 0), 3) AS cum_default_pct
    FROM mart_vintage
    GROUP BY contract_type, pricing_tier, mob
    ORDER BY contract_type, pricing_tier, mob;
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as conn:
        df = conn.execute(query).df()

    df["contract_type"] = df["contract_type"].map(
        lambda x: CONTRACT_TYPE_LABELS.get(x, format_display_label(x))
    )
    df["pricing_tier"] = df["pricing_tier"].map(
        lambda x: PRICING_TIER_LABELS.get(x, format_display_label(x))
    )
    return df


@st.cache_data(ttl=600)
def load_roll_rates() -> pd.DataFrame:
    query = """
    SELECT
        contract_type,
        status_t,
        status_t1,
        SUM(transition_count) AS transitions,
        ROUND(
            100.0 * SUM(transition_count) / SUM(SUM(transition_count)) OVER (PARTITION BY contract_type, status_t),
            2
        ) AS prob_pct
    FROM mart_roll_rates
    GROUP BY contract_type, status_t, status_t1
    ORDER BY contract_type, status_t, status_t1;
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as conn:
        df = conn.execute(query).df()

    df["contract_type"] = df["contract_type"].map(
        lambda x: CONTRACT_TYPE_LABELS.get(x, format_display_label(x))
    )
    df["status_t"] = df["status_t"].map(
        lambda x: DPD_STATUS_LABELS.get(x, format_display_label(x))
    )
    df["status_t1"] = df["status_t1"].map(
        lambda x: DPD_STATUS_LABELS.get(x, format_display_label(x))
    )
    return df


@st.cache_data(ttl=600)
def get_cached_test_portfolio() -> pd.DataFrame:
    return load_portfolio_economics(split="test")


@st.cache_data(ttl=600)
def load_scorecard_features() -> pd.DataFrame:
    query = """
    SELECT
        feature,
        iv,
        bins,
        selected,
        min_iv,
        coefficient
    FROM mart_scorecard_features
    ORDER BY iv DESC;
    """
    with duckdb.connect(str(DB_PATH), read_only=True) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT table_name FROM duckdb_tables();").fetchall()
        }
        if "mart_scorecard_features" not in tables:
            return pd.DataFrame()
        return conn.execute(query).df()


def set_cutoff_state(target_cutoff: int) -> None:
    st.session_state["min_score_cutoff"] = int(target_cutoff)


def main() -> None:
    apply_custom_theme()

    st.title("Credit Vintage Risk & Unit Economics Engine")
    st.caption(
        "End-to-end consumer credit risk warehouse, WoE logistic scorecard, and risk-based pricing simulator (Home Credit Dataset)."
    )

    if not DB_PATH.exists():
        st.error(f"Database not found at {DB_PATH}. Run the SQL and Python pipelines first.")
        return

    df_vintage = load_vintage_data()
    df_roll = load_roll_rates()
    df_test = get_cached_test_portfolio()
    df_features = load_scorecard_features()

    if "min_score_cutoff" not in st.session_state:
        st.session_state["min_score_cutoff"] = 560

    # Sidebar policy simulator controls
    st.sidebar.header("Underwriting & Pricing Policy")
    min_score_cutoff = st.sidebar.slider(
        "Minimum Credit Score Cutoff",
        min_value=int(df_test["credit_score"].min()),
        max_value=int(df_test["credit_score"].max()),
        step=5,
        key="min_score_cutoff",
    )
    pricing_mode = st.sidebar.radio(
        "Pricing Strategy",
        options=["Flat Market APR", "Risk-Based Pricing (Target Margin)"],
    )
    base_apr_pct = st.sidebar.slider("Base / Flat APR (%)", min_value=15.0, max_value=55.0, value=32.0, step=1.0)
    target_margin_pct = st.sidebar.slider(
        "Target Net Spread over Breakeven (%)",
        min_value=2.0,
        max_value=20.0,
        value=8.0,
        step=0.5,
        disabled=(pricing_mode == "Flat Market APR"),
    )
    cost_of_funds_pct = st.sidebar.slider("Cost of Funds (%)", min_value=4.0, max_value=25.0, value=8.0, step=0.5)
    opex_pct = st.sidebar.slider("Operating Expense (%)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)

    # Delegate policy simulation and optimal cutoff calculation to src/simulator.py
    sim, kpis = simulate_policy(
        df=df_test,
        min_score_cutoff=min_score_cutoff,
        pricing_mode=pricing_mode,
        base_apr=base_apr_pct / 100.0,
        target_margin=target_margin_pct / 100.0,
        cost_of_funds=cost_of_funds_pct / 100.0,
        opex_rate=opex_pct / 100.0,
    )
    optimal_cutoff, _ = find_optimal_cutoff(
        df=df_test,
        pricing_mode=pricing_mode,
        base_apr=base_apr_pct / 100.0,
        target_margin=target_margin_pct / 100.0,
        cost_of_funds=cost_of_funds_pct / 100.0,
        opex_rate=opex_pct / 100.0,
    )

    st.sidebar.caption(f"Profit-maximizing cutoff for active settings: {optimal_cutoff}")
    st.sidebar.button(
        f"Apply Optimal Cutoff ({optimal_cutoff})",
        on_click=set_cutoff_state,
        args=(optimal_cutoff,),
    )

    # Top executive KPI strip
    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    k1.metric("Approval Rate (Test)", f"{kpis['approval_rate_pct']:.1f}%", f"{kpis['approved_loans']:,} loans")
    k2.metric("Originated Volume", f"${kpis['approved_volume_m']:,.1f}M")
    k3.metric(
        "Portfolio Default Rate",
        f"{kpis['realized_default_rate_pct']:.2f}%",
        f"vs {kpis['baseline_default_rate_pct']:.2f}% all",
    )
    k4.metric("Expected Loss (EL)", f"${kpis['expected_loss_m']:,.1f}M")
    k5.metric("Expected Net Profit", f"${kpis['expected_net_profit_m']:,.1f}M")

    tab1, tab2, tab3 = st.tabs([
        "1. Vintage & Roll-Rate Dynamics",
        "2. Scorecard & Calibration",
        "3. Unit Economics & Cutoff Simulator",
    ])

    with tab1:
        c1, c2 = st.columns([1.15, 1.0])
        with c1:
            st.subheader("Cumulative Delinquency Curves by Pricing Tier")
            selected_product = st.selectbox(
                "Select Loan Product",
                options=sorted(df_vintage["contract_type"].unique()),
                index=0,
            )
            metric_choice = st.radio(
                "Vintage Metric",
                options=["cum_30dpd_pct", "cum_default_pct"],
                format_func=lambda x: "Cumulative 30+ DPD Rate (%)" if x == "cum_30dpd_pct" else "Cumulative 90+ Default Rate (%)",
                horizontal=True,
            )
            v_sub = df_vintage[df_vintage["contract_type"] == selected_product]
            fig_vintage = px.line(
                v_sub,
                x="mob",
                y=metric_choice,
                color="pricing_tier",
                markers=True,
                category_orders={"pricing_tier": PRICING_TIER_ORDER},
                color_discrete_map=PRICING_TIER_COLORS,
                template="plotly_dark",
                labels={
                    "mob": "Month on Book (MOB)",
                    metric_choice: "Cumulative Rate (%)",
                    "pricing_tier": "APR Tier",
                },
                title=f"{selected_product} - Right-Censored Vintage Curves",
            )
            fig_vintage.update_layout(
                height=420,
                legend_title_text="Pricing Tier",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_vintage, use_container_width=True)

        with c2:
            st.subheader("Monthly Markov Roll-Rate Matrix (%)")
            r_sub = df_roll[df_roll["contract_type"] == selected_product]
            pivot_roll = r_sub.pivot(index="status_t", columns="status_t1", values="prob_pct").fillna(0.0)
            ordered_rows = [s for s in DPD_STATUS_ORDER if s in pivot_roll.index]
            ordered_cols = [s for s in DPD_STATUS_ORDER if s in pivot_roll.columns]
            pivot_roll = pivot_roll.reindex(index=ordered_rows, columns=ordered_cols)

            fig_roll = px.imshow(
                pivot_roll,
                text_auto=".1f",
                aspect="auto",
                color_continuous_scale=[[0.0, DARK_CARD], [0.5, "#2D5B88"], [1.0, SKY_BLUE]],
                template="plotly_dark",
                labels={
                    "x": "Next Month Status (t+1)",
                    "y": "Current Status (t)",
                    "color": "Probability (%)",
                },
                title=f"{selected_product} - Delinquency Transition Matrix",
            )
            fig_roll.update_layout(
                height=465,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_roll, use_container_width=True)

    with tab2:
        st.subheader(f"Out-of-Sample WoE Scorecard Calibration (Test Split: {len(df_test):,} Borrowers)")
        scorecard_metrics = evaluate_scorecard_metrics(
            df_test["target"].to_numpy(),
            df_test["pd_hat"].to_numpy(),
        )
        if not df_features.empty:
            selected_count = int(df_features["selected"].sum())
            min_iv_threshold = float(df_features["min_iv"].iloc[0])
            selected_features_display = f"{selected_count} (IV >= {min_iv_threshold:.2f})"
        else:
            selected_features_display = "Run src.scorecard"

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        m1.metric("Test ROC-AUC", f"{scorecard_metrics['roc_auc']:.4f}")
        m2.metric("Test Gini Coefficient", f"{scorecard_metrics['gini']:.4f}")
        m3.metric("Test KS Statistic", f"{scorecard_metrics['ks']:.4f}")
        m4.metric("Selected WoE Features", selected_features_display)

        cal_df = (
            df_test.groupby(["decile_num", "risk_decile"], as_index=False)
            .agg(
                borrowers=("sk_id_curr", "count"),
                avg_score=("credit_score", "mean"),
                pred_pd_pct=("pd_hat", lambda s: 100.0 * s.mean()),
                actual_default_pct=("target", lambda s: 100.0 * s.mean()),
            )
            .sort_values("decile_num")
        )

        col_a, col_b = st.columns([1.2, 1.0])
        with col_a:
            fig_cal = go.Figure()
            fig_cal.add_trace(
                go.Bar(
                    x=cal_df["risk_decile"],
                    y=cal_df["actual_default_pct"],
                    name="Actual Default Rate (%)",
                    marker_color=SKY_BLUE,
                )
            )
            fig_cal.add_trace(
                go.Scatter(
                    x=cal_df["risk_decile"],
                    y=cal_df["pred_pd_pct"],
                    name="Scorecard Predicted PD (%)",
                    mode="lines+markers",
                    line=dict(color=CARP_RED, width=3),
                    marker=dict(color=CARP_RED, size=7),
                )
            )
            fig_cal.update_layout(
                template="plotly_dark",
                title="Predicted PD vs. Realized Default Rate by Risk Decile",
                xaxis_title="Risk Decile (D1 = Lowest Risk, D10 = Highest Risk)",
                yaxis_title="Default Rate (%)",
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cal, use_container_width=True)

        with col_b:
            fig_hist = px.histogram(
                df_test,
                x="credit_score",
                color=df_test["target"].map({0: "Good (0)", 1: "Default (1)"}),
                color_discrete_map={"Good (0)": SKY_BLUE, "Default (1)": NAVY_BLUE},
                nbins=40,
                barmode="overlay",
                opacity=0.75,
                template="plotly_dark",
                labels={
                    "credit_score": "Credit Score (PDO = 20, Base = 600)",
                    "color": "Outcome",
                    "count": "Borrowers",
                },
                title="Credit Score Separation: Good vs. Defaulted Borrowers",
            )
            fig_hist.add_vline(x=min_score_cutoff, line_dash="dash", line_color=CARP_RED, annotation_text="Cutoff")
            fig_hist.update_layout(
                height=420,
                yaxis_title="Borrowers",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    with tab3:
        st.subheader("Decile-Level Unit Economics under Active Policy")
        decile_econ = summarize_deciles(sim)

        fig_econ = go.Figure()
        fig_econ.add_trace(
            go.Bar(
                x=decile_econ["risk_decile"],
                y=decile_econ["exp_profit_m"],
                name="Expected Net Profit ($M)",
                marker_color=PROFIT_GREEN,
            )
        )
        fig_econ.add_trace(
            go.Scatter(
                x=decile_econ["risk_decile"],
                y=decile_econ["avg_breakeven_apr"],
                name="Breakeven APR (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=CARP_RED, width=3),
                marker=dict(color=CARP_RED, size=7),
            )
        )
        fig_econ.update_layout(
            template="plotly_dark",
            title="Expected Net Profit ($M) vs. Breakeven APR (%) by Risk Decile",
            xaxis_title="Risk Decile",
            yaxis=dict(
                title=dict(text="Expected Net Profit ($M)", font=dict(color=PROFIT_GREEN)),
                tickfont=dict(color=PROFIT_GREEN),
            ),
            yaxis2=dict(
                title=dict(text="Breakeven APR (%)", font=dict(color=CARP_RED)),
                tickfont=dict(color=CARP_RED),
                overlaying="y",
                side="right",
            ),
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_econ, use_container_width=True)

        st.dataframe(
            decile_econ.drop(columns=["decile_num"]).rename(
                columns={
                    "risk_decile": "Decile",
                    "borrowers": "Borrowers",
                    "approved_pct": "Approved (%)",
                    "avg_score": "Avg Score",
                    "avg_pd_pct": "Avg PD (%)",
                    "avg_breakeven_apr": "Breakeven APR (%)",
                    "avg_offered_apr": "Offered APR (%)",
                    "exp_loss_m": "Expected Loss ($M)",
                    "exp_profit_m": "Net Profit ($M)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()