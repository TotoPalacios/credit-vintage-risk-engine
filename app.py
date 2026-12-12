import re
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DB_PATH,
    DEFAULT_ADVERSE_SELECTION_FACTOR,
    DEFAULT_COST_OF_FUNDS,
    DEFAULT_MARKET_APR,
    DEFAULT_MAX_APR_CAP,
    DEFAULT_MIN_SCORE_CUTOFF,
    DEFAULT_OPEX_RATE,
    DEFAULT_PRICE_ELASTICITY,
    DEFAULT_TARGET_MARGIN,
)
from src.db import get_connection
from src.scorecard import evaluate_scorecard_metrics
from src.simulator import (
    find_optimal_cutoff,
    load_portfolio_economics,
    simulate_policy,
    summarize_deciles,
)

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
    "6_Write_Off_Exit": "Write-Off Exit",
    "7_Attrited_Exit": "Attrited Exit",
}
DPD_STATUS_ORDER = [
    "Current",
    "DPD 1-30",
    "DPD 31-60",
    "DPD 61-90",
    "Default 90+",
    "Paid Off",
    "Write-Off Exit",
    "Attrited Exit",
]


def format_display_label(value: str) -> str:
    cleaned = re.sub(r"^\d+_", "", str(value))
    cleaned = cleaned.replace("_", " ").replace("\u2014", "-").replace("\u2013", "-")
    return cleaned.strip()


def apply_custom_theme() -> None:
    st.markdown(
        f"""
        <style>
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
            button[data-baseweb="tab"][aria-selected="true"] {{
                color: {CARP_RED} !important;
                border-bottom-color: {CARP_RED} !important;
            }}
            button[data-baseweb="tab"]:hover {{
                color: {CARP_RED} !important;
            }}
            [data-testid="stTabHighlight"] {{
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
            [data-testid="stHorizontalBlock"]:has([data-testid="stMetric"]) {{
                align-items: stretch !important;
                gap: 1rem !important;
                margin-top: 0.25rem !important;
                margin-bottom: 0.75rem !important;
            }}
            [data-testid="stSidebar"] {{
                background-color: {DARK_CARD} !important;
                border-right: 1px solid {DARK_BORDER} !important;
            }}
            [data-testid="stMetric"] {{
                background-color: {DARK_CARD} !important;
                border: 1px solid {DARK_BORDER} !important;
                border-radius: 6px !important;
                padding: 12px 16px !important;
                height: 145px !important;
                min-height: 145px !important;
                box-sizing: border-box !important;
                display: flex !important;
                flex-direction: column !important;
                justify-content: flex-start !important;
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
        origination_quarter,
        contract_type,
        pricing_tier,
        mob,
        originated_loans,
        originated_principal,
        ever_30dpd_loans,
        defaulted_loans,
        defaulted_ead,
        ultimate_net_loss
    FROM mart_vintage
    ORDER BY origination_quarter, contract_type, pricing_tier, mob;
    """
    with get_connection(read_only=True) as conn:
        df = conn.execute(query).df()

    df["contract_type"] = df["contract_type"].map(
        lambda x: CONTRACT_TYPE_LABELS.get(x, format_display_label(x))
    )
    df["pricing_tier"] = df["pricing_tier"].map(
        lambda x: PRICING_TIER_LABELS.get(x, format_display_label(x))
    )
    df["cohort_label"] = df["origination_quarter"].apply(lambda q: f"Q{int(q)}")
    return df


@st.cache_data(ttl=600)
def load_roll_rates() -> pd.DataFrame:
    query = """
    SELECT
        contract_type,
        pricing_tier,
        status_t,
        status_t1,
        transition_count
    FROM mart_roll_rates
    ORDER BY contract_type, pricing_tier, status_t, status_t1;
    """
    with get_connection(read_only=True) as conn:
        df = conn.execute(query).df()

    df["contract_type"] = df["contract_type"].map(
        lambda x: CONTRACT_TYPE_LABELS.get(x, format_display_label(x))
    )
    df["pricing_tier"] = df["pricing_tier"].map(
        lambda x: PRICING_TIER_LABELS.get(x, format_display_label(x))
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
    with get_connection(read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SELECT table_name FROM duckdb_tables();").fetchall()}
        if "mart_scorecard_features" not in tables:
            return pd.DataFrame()
        return conn.execute("SELECT * FROM mart_scorecard_features ORDER BY iv DESC;").df()


@st.cache_data(ttl=600)
def load_scorecard_points() -> pd.DataFrame:
    with get_connection(read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SELECT table_name FROM duckdb_tables();").fetchall()}
        if "mart_scorecard_points" not in tables:
            return pd.DataFrame()
        return conn.execute("SELECT * FROM mart_scorecard_points;").df()


def set_cutoff_state(target_cutoff: int) -> None:
    st.session_state["min_score_cutoff"] = int(target_cutoff)


def main() -> None:
    apply_custom_theme()

    st.title("Credit Vintage Risk & Unit Economics Engine")
    st.caption(
        "End-to-end consumer credit risk warehouse, monotonic WoE logistic scorecard, and risk-based pricing simulator "
        "(Home Credit Dataset). Monetary figures ($) represent anonymized native currency units, not USD."
    )

    if not DB_PATH.exists():
        st.error(f"Database not found at {DB_PATH}. Run python -m src.run_pipeline first.")
        return

    df_vintage = load_vintage_data()
    df_roll = load_roll_rates()
    df_test = get_cached_test_portfolio()
    df_features = load_scorecard_features()
    df_points = load_scorecard_points()

    if "min_score_cutoff" not in st.session_state:
        st.session_state["min_score_cutoff"] = DEFAULT_MIN_SCORE_CUTOFF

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
    base_apr_pct = st.sidebar.slider(
        "Base / Flat APR (%)", min_value=15.0, max_value=55.0, value=DEFAULT_MARKET_APR * 100.0, step=1.0
    )
    target_margin_pct = st.sidebar.slider(
        "Target Net Spread over Breakeven (%)",
        min_value=2.0,
        max_value=20.0,
        value=DEFAULT_TARGET_MARGIN * 100.0,
        step=0.5,
        disabled=(pricing_mode == "Flat Market APR"),
    )
    max_apr_cap_pct = st.sidebar.slider(
        "Max APR Cap (%)",
        min_value=30.0,
        max_value=80.0,
        value=DEFAULT_MAX_APR_CAP * 100.0,
        step=1.0,
        disabled=(pricing_mode == "Flat Market APR"),
    )
    price_elasticity = st.sidebar.slider(
        "Price Elasticity (Take-Up Decay)",
        min_value=0.0,
        max_value=10.0,
        value=DEFAULT_PRICE_ELASTICITY,
        step=0.5,
        disabled=(pricing_mode == "Flat Market APR"),
    )
    adverse_selection = st.sidebar.slider(
        "Adverse Selection Factor",
        min_value=0.0,
        max_value=4.0,
        value=DEFAULT_ADVERSE_SELECTION_FACTOR,
        step=0.25,
        disabled=(pricing_mode == "Flat Market APR"),
    )
    cost_of_funds_pct = st.sidebar.slider(
        "Cost of Funds (%)", min_value=4.0, max_value=25.0, value=DEFAULT_COST_OF_FUNDS * 100.0, step=0.5
    )
    opex_pct = st.sidebar.slider(
        "Operating Expense (%)", min_value=1.0, max_value=10.0, value=DEFAULT_OPEX_RATE * 100.0, step=0.5
    )

    sim, kpis = simulate_policy(
        df=df_test,
        min_score_cutoff=min_score_cutoff,
        pricing_mode=pricing_mode,
        base_apr=base_apr_pct / 100.0,
        target_margin=target_margin_pct / 100.0,
        cost_of_funds=cost_of_funds_pct / 100.0,
        opex_rate=opex_pct / 100.0,
        max_apr_cap=max_apr_cap_pct / 100.0,
        price_elasticity=price_elasticity,
        adverse_selection_factor=adverse_selection,
    )
    optimal_cutoff, _ = find_optimal_cutoff(
        df=df_test,
        pricing_mode=pricing_mode,
        base_apr=base_apr_pct / 100.0,
        target_margin=target_margin_pct / 100.0,
        cost_of_funds=cost_of_funds_pct / 100.0,
        opex_rate=opex_pct / 100.0,
        max_apr_cap=max_apr_cap_pct / 100.0,
        price_elasticity=price_elasticity,
        adverse_selection_factor=adverse_selection,
    )

    st.sidebar.caption(f"Profit-maximizing cutoff for active settings: {optimal_cutoff}")
    st.sidebar.button(
        f"Apply Optimal Cutoff ({optimal_cutoff})",
        on_click=set_cutoff_state,
        args=(optimal_cutoff,),
    )

    # Top executive KPI strip
    k1, k2, k3, k4, k5 = st.columns(5, gap="medium")
    k1.metric(
        "Approval Rate (Test)",
        f"{kpis['approval_rate_pct']:.1f}%",
        f"Take-up: {kpis['avg_take_up_pct']:.1f}%",
    )
    k2.metric("Expected Funded Volume", f"${kpis['approved_volume_m']:,.1f}M")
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
        f1, f2, f3 = st.columns([1.0, 1.0, 1.2])
        with f1:
            selected_product = st.selectbox(
                "Loan Product",
                options=sorted(df_vintage["contract_type"].unique()),
                index=0,
            )
        with f2:
            vintage_view = st.radio(
                "Vintage Breakdown",
                options=["By Origination Cohort", "By Pricing Tier"],
                horizontal=True,
            )
        with f3:
            metric_choice = st.selectbox(
                "Vintage Metric",
                options=[
                    "cum_30dpd_pct",
                    "cum_default_pct",
                    "cum_ead_default_pct",
                    "cum_net_loss_pct",
                ],
                format_func=lambda x: {
                    "cum_30dpd_pct": "Cumulative 30+ DPD Rate (%)",
                    "cum_default_pct": "Cumulative 90+ Default Rate (%)",
                    "cum_ead_default_pct": "Cumulative EAD Default Rate (%)",
                    "cum_net_loss_pct": "Cumulative Net Loss Rate (%)",
                }[x],
            )

        c1, c2 = st.columns([1.15, 1.0])
        with c1:
            v_prod = df_vintage[df_vintage["contract_type"] == selected_product]
            if vintage_view == "By Origination Cohort":
                available_cohorts = sorted(v_prod["origination_quarter"].unique())
                default_cohorts = available_cohorts[-8:] if len(available_cohorts) > 8 else available_cohorts
                selected_cohorts = st.multiselect(
                    "Origination Quarters (-1 = most recent)",
                    options=available_cohorts,
                    default=default_cohorts,
                    format_func=lambda q: f"Q{int(q)}",
                )
                v_filtered = v_prod[v_prod["origination_quarter"].isin(selected_cohorts)]
                group_col = "cohort_label"
                color_map = None
                cat_orders = {"cohort_label": [f"Q{int(q)}" for q in sorted(selected_cohorts)]}
            else:
                v_filtered = v_prod
                group_col = "pricing_tier"
                color_map = PRICING_TIER_COLORS
                cat_orders = {"pricing_tier": PRICING_TIER_ORDER}

            v_agg = (
                v_filtered.groupby([group_col, "mob"], as_index=False)
                .agg(
                    originated_loans=("originated_loans", "sum"),
                    originated_principal=("originated_principal", "sum"),
                    ever_30dpd_loans=("ever_30dpd_loans", "sum"),
                    defaulted_loans=("defaulted_loans", "sum"),
                    defaulted_ead=("defaulted_ead", "sum"),
                    ultimate_net_loss=("ultimate_net_loss", "sum"),
                )
            )
            v_agg["cum_30dpd_pct"] = 100.0 * v_agg["ever_30dpd_loans"] / v_agg["originated_loans"]
            v_agg["cum_default_pct"] = 100.0 * v_agg["defaulted_loans"] / v_agg["originated_loans"]
            v_agg["cum_ead_default_pct"] = 100.0 * v_agg["defaulted_ead"] / v_agg["originated_principal"]
            v_agg["cum_net_loss_pct"] = 100.0 * v_agg["ultimate_net_loss"] / v_agg["originated_principal"]

            fig_vintage = px.line(
                v_agg,
                x="mob",
                y=metric_choice,
                color=group_col,
                markers=True,
                category_orders=cat_orders,
                color_discrete_map=color_map,
                template="plotly_dark",
                labels={"mob": "Month on Book (MOB)", metric_choice: "Cumulative Rate (%)"},
                title=f"{selected_product} - Right-Censored Vintage Curves ({vintage_view})",
            )
            fig_vintage.update_layout(
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_vintage, use_container_width=True)

        with c2:
            selected_tier = st.selectbox(
                "Roll-Rate Pricing Tier Filter",
                options=["All Tiers"] + PRICING_TIER_ORDER,
                index=0,
            )
            r_sub = df_roll[df_roll["contract_type"] == selected_product]
            if selected_tier != "All Tiers":
                r_sub = r_sub[r_sub["pricing_tier"] == selected_tier]

            r_agg = r_sub.groupby(["status_t", "status_t1"], as_index=False)["transition_count"].sum()
            r_agg["prob_pct"] = (
                100.0 * r_agg["transition_count"] / r_agg.groupby("status_t")["transition_count"].transform("sum")
            )
            pivot_roll = r_agg.pivot(index="status_t", columns="status_t1", values="prob_pct").fillna(0.0)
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
                title=f"{selected_product} ({selected_tier}) - Roll-Rate Matrix",
            )
            fig_roll.update_layout(
                height=440,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_roll, use_container_width=True)

    with tab2:
        st.subheader(f"Out-of-Sample Monotonic WoE Scorecard (Test Split: {len(df_test):,} Borrowers)")
        scorecard_metrics = evaluate_scorecard_metrics(
            df_test["target"].to_numpy(),
            df_test["pd_hat"].to_numpy(),
        )
        m1, m2, m3, m4, m5 = st.columns(5, gap="medium")
        m1.metric("Test ROC-AUC", f"{scorecard_metrics['roc_auc']:.4f}")
        m2.metric("Test Gini", f"{scorecard_metrics['gini']:.4f}")
        m3.metric("Test KS", f"{scorecard_metrics['ks']:.4f}")
        m4.metric("Brier Score", f"{scorecard_metrics['brier_score']:.4f}")
        m5.metric(
            "Cal Slope / Int",
            f"{scorecard_metrics['cal_slope']:.2f}",
            f"Int: {scorecard_metrics['cal_intercept']:.3f}",
        )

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

        if not df_points.empty:
            with st.expander("View Additive Scorecard Points Table (Bin-Level WoE & Points)"):
                st.dataframe(df_points, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Decile-Level Unit Economics under Active Policy")
        decile_econ = summarize_deciles(sim)

        fig_econ = go.Figure()
        fig_econ.add_trace(
            go.Bar(
                x=decile_econ["risk_decile"],
                y=decile_econ["exp_profit_m"],
                name="Expected Funded Net Profit ($M)",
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
            title="Expected Funded Net Profit ($M) vs. Breakeven APR (%) by Risk Decile",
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
                    "avg_take_up_pct": "Take-Up (%)",
                    "avg_score": "Avg Score",
                    "avg_pd_pct": "Effective PD (%)",
                    "avg_breakeven_apr": "Breakeven APR (%)",
                    "avg_offered_apr": "Offered APR (%)",
                    "exp_loss_m": "Funded EL ($M)",
                    "exp_profit_m": "Funded Profit ($M)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "Note: Monetary figures ($M) reflect Home Credit's anonymized native currency units, not USD."
        )


if __name__ == "__main__":
    main()