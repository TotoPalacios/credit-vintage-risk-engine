from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_ADVERSE_SELECTION_FACTOR,
    DEFAULT_COST_OF_FUNDS,
    DEFAULT_MARKET_APR,
    DEFAULT_MAX_APR_CAP,
    DEFAULT_MIN_SCORE_CUTOFF,
    DEFAULT_MIN_TAKE_UP,
    DEFAULT_OPEX_RATE,
    DEFAULT_PRICE_ELASTICITY,
    DEFAULT_TARGET_MARGIN,
)
from src.db import get_connection
from src.economics import compute_unit_economics

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


def load_portfolio_economics(split: str = "test") -> pd.DataFrame:
    # load scored borrower unit economics from duckdb
    query = (SQL_DIR / "08_load_portfolio_economics.sql").read_text(encoding="utf-8")
    with get_connection(read_only=True) as conn:
        return conn.execute(query, [split]).df()


def compute_breakeven_pricing(
    df: pd.DataFrame,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    opex_rate: float = DEFAULT_OPEX_RATE,
) -> pd.DataFrame:
    # compute breakeven apr via shared economics module
    out = compute_unit_economics(
        df=df,
        offered_apr=0.0,
        cost_of_funds=cost_of_funds,
        opex_rate=opex_rate,
    )
    out["sim_breakeven_apr"] = out["breakeven_apr"]
    return out


def simulate_policy(
    df: pd.DataFrame,
    min_score_cutoff: int = DEFAULT_MIN_SCORE_CUTOFF,
    pricing_mode: str = "Flat Market APR",
    base_apr: float = DEFAULT_MARKET_APR,
    target_margin: float = DEFAULT_TARGET_MARGIN,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    opex_rate: float = DEFAULT_OPEX_RATE,
    max_apr_cap: float = DEFAULT_MAX_APR_CAP,
    price_elasticity: float = DEFAULT_PRICE_ELASTICITY,
    adverse_selection_factor: float = DEFAULT_ADVERSE_SELECTION_FACTOR,
    haircut_score_band: tuple[int, int] | None = None,
    limit_haircut_factor: float = 1.0,
) -> tuple[pd.DataFrame, dict]:
    # simulate underwriting approval cutoff, optional limit haircut, and pricing strategy
    if not 0.0 < limit_haircut_factor <= 1.0:
        raise ValueError("limit_haircut_factor must be in (0, 1]")

    work = df.copy()
    if haircut_score_band is not None and limit_haircut_factor < 1.0:
        low_s, high_s = haircut_score_band
        hc_mask = (work["credit_score"] >= low_s) & (work["credit_score"] < high_s)
        work.loc[hc_mask, "amt_credit"] = work.loc[hc_mask, "amt_credit"] * limit_haircut_factor
        work.loc[hc_mask, "ead"] = work.loc[hc_mask, "ead"] * limit_haircut_factor
        work.loc[hc_mask, "expected_loss"] = work.loc[hc_mask, "expected_loss"] * limit_haircut_factor

    sim = compute_breakeven_pricing(work, cost_of_funds=cost_of_funds, opex_rate=opex_rate)
    sim["approved"] = sim["credit_score"] >= min_score_cutoff

    if pricing_mode == "Flat Market APR":
        offered_apr = np.full(len(sim), float(base_apr), dtype=float)
    else:
        raw_rbp_apr = np.maximum(float(base_apr), sim["sim_breakeven_apr"] + float(target_margin))
        offered_apr = np.minimum(float(max_apr_cap), raw_rbp_apr)

    # model take-up decay and adverse selection when offered apr exceeds market base apr
    apr_premium = np.maximum(0.0, offered_apr - float(base_apr))
    take_up_prob = np.maximum(DEFAULT_MIN_TAKE_UP, np.exp(-float(price_elasticity) * apr_premium))
    effective_pd = np.clip(
        sim["pd_hat"] * (1.0 + float(adverse_selection_factor) * apr_premium),
        0.0,
        1.0,
    )

    # shortcut: sim_breakeven_apr uses base pd_hat before adverse selection feedback, upgrade to fixed-point solver when calibrating real offer curves
    sim["offered_apr"] = offered_apr
    sim["take_up_prob"] = take_up_prob
    sim["effective_pd"] = effective_pd
    sim["expected_loss"] = sim["effective_pd"] * sim["lgd"] * sim["ead"]

    sim = compute_unit_economics(
        df=sim,
        offered_apr=offered_apr,
        cost_of_funds=cost_of_funds,
        opex_rate=opex_rate,
        pd_col="effective_pd",
    )
    sim["sim_net_profit"] = sim["expected_net_profit"]
    sim["funded_weight"] = np.where(sim["approved"], sim["take_up_prob"], 0.0)
    sim["expected_funded_volume"] = sim["funded_weight"] * sim["amt_credit"]
    sim["expected_funded_el"] = sim["funded_weight"] * sim["expected_loss"]
    sim["expected_funded_profit"] = sim["funded_weight"] * sim["sim_net_profit"]
    sim["realized_default_loss"] = sim["target"] * sim["lgd"] * sim["ead"]

    approved_df = sim[sim["approved"]]
    total_count = len(sim)
    approved_count = len(approved_df)
    expected_funded_loans = float(sim["funded_weight"].sum())

    kpis = {
        "min_score_cutoff": int(min_score_cutoff),
        "total_borrowers": int(total_count),
        "approved_loans": int(approved_count),
        "expected_funded_loans": round(expected_funded_loans, 1),
        "approval_rate_pct": round(100.0 * approved_count / total_count, 2) if total_count > 0 else 0.0,
        "avg_take_up_pct": round(100.0 * float(approved_df["take_up_prob"].mean()), 2) if approved_count > 0 else 0.0,
        "approved_volume": float(sim["expected_funded_volume"].sum()),
        "approved_volume_m": round(float(sim["expected_funded_volume"].sum()) / 1e6, 2),
        "realized_default_rate_pct": round(100.0 * float(approved_df["target"].mean()), 2) if approved_count > 0 else 0.0,
        "baseline_default_rate_pct": round(100.0 * float(sim["target"].mean()), 2) if total_count > 0 else 0.0,
        "expected_loss": float(sim["expected_funded_el"].sum()),
        "expected_loss_m": round(float(sim["expected_funded_el"].sum()) / 1e6, 2),
        "realized_default_loss": float((approved_df["take_up_prob"] * approved_df["realized_default_loss"]).sum()),
        "realized_default_loss_m": round(
            float((approved_df["take_up_prob"] * approved_df["realized_default_loss"]).sum()) / 1e6, 2
        ),
        "expected_net_profit": float(sim["expected_funded_profit"].sum()),
        "expected_net_profit_m": round(float(sim["expected_funded_profit"].sum()) / 1e6, 2),
    }
    return sim, kpis


def summarize_deciles(sim: pd.DataFrame) -> pd.DataFrame:
    # aggregate simulated portfolio metrics by risk decile
    return (
        sim.groupby(["decile_num", "risk_decile"], as_index=False)
        .agg(
            borrowers=("sk_id_curr", "count"),
            approved_pct=("approved", lambda s: round(100.0 * s.mean(), 1)),
            avg_take_up_pct=("take_up_prob", lambda s: round(100.0 * s.mean(), 1)),
            avg_score=("credit_score", lambda s: round(s.mean(), 0)),
            avg_pd_pct=("effective_pd", lambda s: round(100.0 * s.mean(), 2)),
            avg_breakeven_apr=("sim_breakeven_apr", lambda s: round(100.0 * s.mean(), 1)),
            avg_offered_apr=("offered_apr", lambda s: round(100.0 * s.mean(), 1)),
            exp_loss_m=("expected_funded_el", lambda s: round(s.sum() / 1e6, 2)),
            exp_profit_m=("expected_funded_profit", lambda s: round(s.sum() / 1e6, 2)),
        )
        .sort_values("decile_num")
        .reset_index(drop=True)
    )


def find_optimal_cutoff(
    df: pd.DataFrame,
    pricing_mode: str = "Flat Market APR",
    base_apr: float = DEFAULT_MARKET_APR,
    target_margin: float = DEFAULT_TARGET_MARGIN,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    opex_rate: float = DEFAULT_OPEX_RATE,
    max_apr_cap: float = DEFAULT_MAX_APR_CAP,
    price_elasticity: float = DEFAULT_PRICE_ELASTICITY,
    adverse_selection_factor: float = DEFAULT_ADVERSE_SELECTION_FACTOR,
    step: int = 5,
) -> tuple[int, pd.DataFrame]:
    # evaluate score cutoffs across portfolio distribution and return profit-maximizing threshold
    sim_all, _ = simulate_policy(
        df=df,
        min_score_cutoff=int(df["credit_score"].min()),
        pricing_mode=pricing_mode,
        base_apr=base_apr,
        target_margin=target_margin,
        cost_of_funds=cost_of_funds,
        opex_rate=opex_rate,
        max_apr_cap=max_apr_cap,
        price_elasticity=price_elasticity,
        adverse_selection_factor=adverse_selection_factor,
    )

    scores = sim_all["credit_score"].to_numpy()
    take_up = sim_all["take_up_prob"].to_numpy()
    volumes = (sim_all["amt_credit"] * take_up).to_numpy()
    exp_losses = (sim_all["expected_loss"] * take_up).to_numpy()
    realized_losses = (sim_all["realized_default_loss"] * take_up).to_numpy()
    profits = (sim_all["sim_net_profit"] * take_up).to_numpy()
    targets = sim_all["target"].to_numpy()

    min_score = int(scores.min())
    max_score = int(scores.max())
    candidate_cutoffs = list(range(min_score, max_score + 1, step))

    rows = []
    total_loans = len(sim_all)
    for cutoff in candidate_cutoffs:
        mask = scores >= cutoff
        approved_cnt = int(mask.sum())
        if approved_cnt == 0:
            continue

        rows.append(
            {
                "cutoff_score": cutoff,
                "approved_loans": approved_cnt,
                "approval_rate_pct": round(100.0 * approved_cnt / total_loans, 2),
                "avg_take_up_pct": round(100.0 * float(take_up[mask].mean()), 2),
                "approved_volume_m": round(float(volumes[mask].sum()) / 1e6, 2),
                "default_rate_pct": round(100.0 * float(targets[mask].mean()), 2),
                "expected_loss_m": round(float(exp_losses[mask].sum()) / 1e6, 2),
                "realized_loss_m": round(float(realized_losses[mask].sum()) / 1e6, 2),
                "expected_net_profit_m": round(float(profits[mask].sum()) / 1e6, 2),
            }
        )

    curve_df = pd.DataFrame(rows)
    best_idx = int(curve_df["expected_net_profit_m"].idxmax())
    optimal_cutoff = int(curve_df.loc[best_idx, "cutoff_score"])
    return optimal_cutoff, curve_df


if __name__ == "__main__":
    df_test = load_portfolio_economics(split="test")

    print("=== baseline policy simulation (cutoff=560, flat 32% apr, 8% cof, 3% opex) ===")
    sim_base, kpis_base = simulate_policy(df_test, min_score_cutoff=560)
    for k, v in kpis_base.items():
        print(f"{k}: {v}")

    print("\n=== risk-based pricing under stressed 22% cof (55% apr cap, elasticity=4.0) ===")
    sim_rbp, kpis_rbp = simulate_policy(
        df_test,
        min_score_cutoff=560,
        pricing_mode="Risk-Based Pricing (Target Margin)",
        base_apr=0.32,
        target_margin=0.08,
        cost_of_funds=0.22,
        opex_rate=0.03,
    )
    print(f"Avg Take-Up: {kpis_rbp['avg_take_up_pct']}% | Expected Net Profit: ${kpis_rbp['expected_net_profit_m']:,.2f}M")
    print(summarize_deciles(sim_rbp).to_string(index=False))