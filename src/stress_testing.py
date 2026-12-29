from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_COST_OF_FUNDS,
    DEFAULT_MARKET_APR,
    DEFAULT_MIN_SCORE_CUTOFF,
    DEFAULT_OPEX_RATE,
)
from src.simulator import simulate_policy

MARKOV_STATES = [
    "0_Current",
    "1_DPD_1_30",
    "2_DPD_31_60",
    "3_DPD_61_90",
    "4_Default_90Plus",
    "5_Paid_Off",
    "6_Write_Off_Exit",
    "7_Attrited_Exit",
]
ABSORBING_DEFAULT_STATES = {"4_Default_90Plus", "6_Write_Off_Exit"}
ABSORBING_NON_DEFAULT_STATES = {"5_Paid_Off", "7_Attrited_Exit"}

DEFAULT_MACRO_SCENARIOS = [
    {"scenario": "Base", "pd_multiplier": 1.00, "lgd_shock": 0.00, "cof_shock": 0.00},
    {"scenario": "Adverse", "pd_multiplier": 1.35, "lgd_shock": 0.05, "cof_shock": 0.03},
    {"scenario": "Severely Adverse", "pd_multiplier": 1.75, "lgd_shock": 0.10, "cof_shock": 0.06},
]


def build_transition_matrix(roll_rates_df: pd.DataFrame) -> pd.DataFrame:
    # aggregate mart_roll_rates into an 8x8 absorbing markov matrix for cumulative pd projection
    states = MARKOV_STATES
    idx_map = {s: i for i, s in enumerate(states)}
    mat = np.zeros((len(states), len(states)), dtype=float)

    if "transition_count" in roll_rates_df.columns:
        grouped = (
            roll_rates_df.groupby(["status_t", "status_t1"], as_index=False)["transition_count"].sum()
        )
        for _, r in grouped.iterrows():
            s0, s1 = str(r["status_t"]), str(r["status_t1"])
            if s0 in idx_map and s1 in idx_map:
                mat[idx_map[s0], idx_map[s1]] += float(r["transition_count"])
    else:
        for _, r in roll_rates_df.iterrows():
            s0, s1 = str(r["status_t"]), str(r["status_t1"])
            if s0 in idx_map and s1 in idx_map:
                mat[idx_map[s0], idx_map[s1]] += float(r["transition_prob_pct"])

    # enforce absorbing states for cumulative ever-default pd (ifrs 9)
    for i, s in enumerate(states):
        if s in ABSORBING_DEFAULT_STATES or s in ABSORBING_NON_DEFAULT_STATES:
            mat[i, :] = 0.0
            mat[i, i] = 1.0
        else:
            row_sum = mat[i, :].sum()
            if row_sum > 0:
                mat[i, :] /= row_sum
            else:
                mat[i, i] = 1.0

    return pd.DataFrame(mat, index=states, columns=states)


def project_markov_pd(transition_matrix: pd.DataFrame, horizon_months: int) -> pd.Series:
    # cumulative probability of reaching 90+ dpd default within horizon_months via P^T
    if horizon_months < 1:
        raise ValueError("horizon_months must be >= 1")
    p_t = np.linalg.matrix_power(transition_matrix.to_numpy(dtype=float), horizon_months)
    df_pt = pd.DataFrame(p_t, index=transition_matrix.index, columns=transition_matrix.columns)
    default_cols = [c for c in ABSORBING_DEFAULT_STATES if c in df_pt.columns]
    return df_pt[default_cols].sum(axis=1).clip(0.0, 1.0)


def compute_ifrs9_staging_pds(
    roll_rates_df: pd.DataFrame,
    lifetime_months: int = 24,
) -> pd.DataFrame:
    # map delinquency buckets into ifrs 9 stages: stage 1 (12m pd), stage 2 (sicr >=30 dpd, lifetime pd), stage 3 (default)
    mat = build_transition_matrix(roll_rates_df)
    pd_12m = project_markov_pd(mat, 12)
    pd_life = project_markov_pd(mat, lifetime_months)

    stage_map = [
        ("0_Current", "Stage 1 (12m ECL)", float(pd_12m["0_Current"]), float(pd_life["0_Current"])),
        ("1_DPD_1_30", "Stage 1 (12m ECL)", float(pd_12m["1_DPD_1_30"]), float(pd_life["1_DPD_1_30"])),
        ("2_DPD_31_60", "Stage 2 (Lifetime ECL)", float(pd_12m["2_DPD_31_60"]), float(pd_life["2_DPD_31_60"])),
        ("3_DPD_61_90", "Stage 2 (Lifetime ECL)", float(pd_12m["3_DPD_61_90"]), float(pd_life["3_DPD_61_90"])),
        ("4_Default_90Plus", "Stage 3 (Default)", 1.0, 1.0),
    ]
    rows = []
    for bucket, stage, p12, plife in stage_map:
        applied_pd = p12 if stage.startswith("Stage 1") else plife
        rows.append(
            {
                "dpd_bucket": bucket,
                "ifrs9_stage": stage,
                "pd_12m_pct": round(100.0 * p12, 2),
                "pd_lifetime_pct": round(100.0 * plife, 2),
                "applied_ecl_pd_pct": round(100.0 * applied_pd, 2),
            }
        )
    return pd.DataFrame(rows)


def run_macro_stress_test(
    df: pd.DataFrame,
    min_score_cutoff: int = DEFAULT_MIN_SCORE_CUTOFF,
    pricing_mode: str = "Flat Market APR",
    base_apr: float = DEFAULT_MARKET_APR,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    opex_rate: float = DEFAULT_OPEX_RATE,
    scenarios: list[dict] | None = None,
) -> pd.DataFrame:
    # ccar-style macro stress test shocking pd, lgd, and funding costs
    spec = scenarios or DEFAULT_MACRO_SCENARIOS
    rows = []
    base_profit = None

    for sc in spec:
        stressed = df.copy()
        stressed["pd_hat"] = np.clip(stressed["pd_hat"] * float(sc["pd_multiplier"]), 0.0, 1.0)
        stressed["lgd"] = np.clip(stressed["lgd"] + float(sc["lgd_shock"]), 0.0, 1.0)
        stressed["expected_loss"] = stressed["pd_hat"] * stressed["lgd"] * stressed["ead"]

        _, kpis = simulate_policy(
            df=stressed,
            min_score_cutoff=min_score_cutoff,
            pricing_mode=pricing_mode,
            base_apr=base_apr,
            cost_of_funds=cost_of_funds + float(sc["cof_shock"]),
            opex_rate=opex_rate,
        )
        profit_m = kpis["expected_net_profit_m"]
        if base_profit is None:
            base_profit = profit_m
        vol = kpis["approved_volume"]
        el_rate_pct = round(100.0 * kpis["expected_loss"] / vol, 2) if vol > 0 else 0.0

        rows.append(
            {
                "scenario": sc["scenario"],
                "pd_multiplier": float(sc["pd_multiplier"]),
                "lgd_shock_bps": round(float(sc["lgd_shock"]) * 10_000),
                "cof_shock_bps": round(float(sc["cof_shock"]) * 10_000),
                "approved_volume_m": kpis["approved_volume_m"],
                "expected_loss_m": kpis["expected_loss_m"],
                "el_rate_pct": el_rate_pct,
                "expected_net_profit_m": profit_m,
                "profit_delta_vs_base_m": round(profit_m - base_profit, 2),
            }
        )

    return pd.DataFrame(rows)
