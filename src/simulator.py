from pathlib import Path
import sys

# ensure project root is importable when running file directly via vs code play button
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.db import get_connection


def load_portfolio_economics(split: str = "test") -> pd.DataFrame:
    # load scored borrower unit economics from duckdb
    query = """
    SELECT
        sk_id_curr,
        split,
        target,
        amt_credit,
        amt_annuity,
        credit_to_income,
        pd_hat,
        credit_score,
        risk_decile,
        decile_num,
        est_term_months,
        ead,
        lgd,
        expected_loss,
        breakeven_apr
    FROM mart_portfolio_economics
    WHERE split = ?;
    """
    with get_connection(read_only=True) as conn:
        return conn.execute(query, [split]).df()


def compute_breakeven_pricing(
    df: pd.DataFrame,
    cost_of_funds: float = 0.08,
    opex_rate: float = 0.03,
) -> pd.DataFrame:
    # compute amortized annual expected loss rate and minimum breakeven apr
    out = df.copy()
    term_years = out["est_term_months"] / 12.0
    avg_bal_factor = (out["est_term_months"] + 1.0) / (2.0 * out["est_term_months"])
    annual_el_rate = (out["expected_loss"] / out["amt_credit"]) / (term_years * avg_bal_factor)

    out["term_years"] = term_years
    out["avg_bal_factor"] = avg_bal_factor
    out["sim_breakeven_apr"] = annual_el_rate + cost_of_funds + opex_rate
    return out


def simulate_policy(
    df: pd.DataFrame,
    min_score_cutoff: int = 560,
    pricing_mode: str = "Flat Market APR",
    base_apr: float = 0.32,
    target_margin: float = 0.08,
    cost_of_funds: float = 0.08,
    opex_rate: float = 0.03,
) -> tuple[pd.DataFrame, dict]:
    # simulate underwriting approval cutoff and pricing strategy on borrower portfolio
    sim = compute_breakeven_pricing(df, cost_of_funds=cost_of_funds, opex_rate=opex_rate)
    sim["approved"] = sim["credit_score"] >= min_score_cutoff

    if pricing_mode == "Flat Market APR":
        sim["offered_apr"] = float(base_apr)
    else:
        sim["offered_apr"] = np.maximum(
            float(base_apr),
            sim["sim_breakeven_apr"] + float(target_margin),
        )

    gross_interest = sim["amt_credit"] * sim["offered_apr"] * sim["term_years"] * sim["avg_bal_factor"]
    funding_opex_cost = (
        sim["amt_credit"] * (cost_of_funds + opex_rate) * sim["term_years"] * sim["avg_bal_factor"]
    )
    sim["sim_net_profit"] = gross_interest - funding_opex_cost - sim["expected_loss"]
    sim["realized_default_loss"] = sim["target"] * sim["lgd"] * sim["ead"]

    approved_df = sim[sim["approved"]]
    total_count = len(sim)
    approved_count = len(approved_df)

    kpis = {
        "min_score_cutoff": int(min_score_cutoff),
        "total_borrowers": int(total_count),
        "approved_loans": int(approved_count),
        "approval_rate_pct": round(100.0 * approved_count / total_count, 2) if total_count > 0 else 0.0,
        "approved_volume": float(approved_df["amt_credit"].sum()),
        "approved_volume_m": round(float(approved_df["amt_credit"].sum()) / 1e6, 2),
        "realized_default_rate_pct": round(100.0 * float(approved_df["target"].mean()), 2) if approved_count > 0 else 0.0,
        "baseline_default_rate_pct": round(100.0 * float(sim["target"].mean()), 2) if total_count > 0 else 0.0,
        "expected_loss": float(approved_df["expected_loss"].sum()),
        "expected_loss_m": round(float(approved_df["expected_loss"].sum()) / 1e6, 2),
        "realized_default_loss": float(approved_df["realized_default_loss"].sum()),
        "realized_default_loss_m": round(float(approved_df["realized_default_loss"].sum()) / 1e6, 2),
        "expected_net_profit": float(approved_df["sim_net_profit"].sum()),
        "expected_net_profit_m": round(float(approved_df["sim_net_profit"].sum()) / 1e6, 2),
    }
    return sim, kpis


def summarize_deciles(sim: pd.DataFrame) -> pd.DataFrame:
    # aggregate simulated portfolio metrics by risk decile
    return (
        sim.groupby(["decile_num", "risk_decile"], as_index=False)
        .agg(
            borrowers=("sk_id_curr", "count"),
            approved_pct=("approved", lambda s: round(100.0 * s.mean(), 1)),
            avg_score=("credit_score", lambda s: round(s.mean(), 0)),
            avg_pd_pct=("pd_hat", lambda s: round(100.0 * s.mean(), 2)),
            avg_breakeven_apr=("sim_breakeven_apr", lambda s: round(100.0 * s.mean(), 1)),
            avg_offered_apr=("offered_apr", lambda s: round(100.0 * s.mean(), 1)),
            exp_loss_m=("expected_loss", lambda s: round(s.sum() / 1e6, 2)),
            exp_profit_m=("sim_net_profit", lambda s: round(s.sum() / 1e6, 2)),
        )
        .sort_values("decile_num")
        .reset_index(drop=True)
    )


def find_optimal_cutoff(
    df: pd.DataFrame,
    pricing_mode: str = "Flat Market APR",
    base_apr: float = 0.32,
    target_margin: float = 0.08,
    cost_of_funds: float = 0.08,
    opex_rate: float = 0.03,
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
    )

    scores = sim_all["credit_score"].to_numpy()
    volumes = sim_all["amt_credit"].to_numpy()
    exp_losses = sim_all["expected_loss"].to_numpy()
    realized_losses = sim_all["realized_default_loss"].to_numpy()
    profits = sim_all["sim_net_profit"].to_numpy()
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

    opt_base, _ = find_optimal_cutoff(df_test, pricing_mode="Flat Market APR", base_apr=0.32, cost_of_funds=0.08)
    print(f"\nOptimal cutoff under baseline 8% CoF: {opt_base}")

    opt_stress, stress_curve = find_optimal_cutoff(
        df_test,
        pricing_mode="Flat Market APR",
        base_apr=0.32,
        cost_of_funds=0.22,
        opex_rate=0.03,
    )
    best_stress_row = stress_curve[stress_curve["cutoff_score"] == opt_stress].to_dict(orient="records")[0]
    print(f"Optimal cutoff under stressed 22% CoF: {opt_stress} -> {best_stress_row}")