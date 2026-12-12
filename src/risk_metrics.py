from pathlib import Path
import sys

# ensure project root is importable when running file directly via vs code play button
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_COST_OF_FUNDS,
    DEFAULT_MARKET_APR,
    DEFAULT_OPEX_RATE,
    EAD_FACTOR_BOUNDS,
    FALLBACK_EAD_FACTOR,
    FALLBACK_LGD,
    LGD_BOUNDS,
)
from src.db import get_connection
from src.economics import compute_unit_economics


def estimate_empirical_lgd_ead() -> tuple[float, float]:
    # estimate empirical ead factor and lgd directly from mart_loan_tape (single source of truth)
    query = """
    WITH defaulted_cash_loans AS (
        SELECT
            sk_id_prev,
            MAX(amt_credit) AS amt_credit,
            MAX(ead_at_default) AS ead_amount,
            MAX(recovered_after_default) AS recovered_amount
        FROM mart_loan_tape
        WHERE contract_type = 'Cash loans'
          AND first_default_mob IS NOT NULL
        GROUP BY sk_id_prev
    )
    SELECT
        COUNT(*) AS defaulted_loans,
        ROUND(SUM(ead_amount) / NULLIF(SUM(amt_credit), 0), 4) AS empirical_ead_factor,
        ROUND(
            1.0 - LEAST(1.0, SUM(recovered_amount) / NULLIF(SUM(ead_amount), 0)),
            4
        ) AS empirical_lgd
    FROM defaulted_cash_loans
    WHERE ead_amount > 0;
    """
    with get_connection(read_only=True) as conn:
        res = conn.execute(query).fetchone()

    if not res or res[1] is None or res[2] is None:
        print("WARNING: insufficient defaulted loans for empirical calibration; using fallback EAD/LGD.")
        return FALLBACK_EAD_FACTOR, FALLBACK_LGD

    defaulted_cnt, raw_ead_factor, raw_lgd = int(res[0]), float(res[1]), float(res[2])
    ead_low, ead_high = EAD_FACTOR_BOUNDS
    lgd_low, lgd_high = LGD_BOUNDS

    ead_factor = float(np.clip(raw_ead_factor, ead_low, ead_high))
    lgd = float(np.clip(raw_lgd, lgd_low, lgd_high))

    if ead_factor != raw_ead_factor:
        print(
            f"WARNING: raw empirical EAD factor ({raw_ead_factor:.2%}) outside bounds "
            f"[{ead_low:.0%}, {ead_high:.0%}]; clipped to {ead_factor:.2%} (n={defaulted_cnt:,})."
        )
    if lgd != raw_lgd:
        print(
            f"WARNING: raw empirical LGD ({raw_lgd:.2%}) outside bounds "
            f"[{lgd_low:.0%}, {lgd_high:.0%}]; clipped to {lgd:.2%} (n={defaulted_cnt:,})."
        )

    print(
        f"Empirical calibration (n={defaulted_cnt:,} defaulted cash loans) | "
        f"Raw EAD: {raw_ead_factor:.2%} -> {ead_factor:.2%} | Raw LGD: {raw_lgd:.2%} -> {lgd:.2%}"
    )
    return ead_factor, lgd


def estimate_term_months(amt_credit: np.ndarray, amt_annuity: np.ndarray, ref_apr: float = 0.30) -> np.ndarray:
    # infer loan term in months from credit and annuity using standard annuity formula
    monthly_rate = ref_apr / 12.0
    ratio = np.clip((amt_credit * monthly_rate) / np.maximum(amt_annuity, 1.0), 0.05, 0.95)
    months = -np.log(1.0 - ratio) / np.log(1.0 + monthly_rate)
    return np.clip(np.round(months, 0), 6, 60).astype(int)


def build_portfolio_economics(
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    opex_rate: float = DEFAULT_OPEX_RATE,
    market_apr: float = DEFAULT_MARKET_APR,
) -> None:
    ead_factor, lgd = estimate_empirical_lgd_ead()
    print(f"Calibrated risk parameters | EAD Factor: {ead_factor:.2%}, LGD: {lgd:.2%}")

    with get_connection(read_only=True) as conn:
        df = conn.execute("SELECT * FROM mart_scored_borrowers").df()

    df["decile_num"] = df["risk_decile"].str.replace("D", "", regex=False).astype(int)
    df["est_term_months"] = estimate_term_months(
        df["amt_credit"].to_numpy(),
        df["amt_annuity"].to_numpy(),
        ref_apr=market_apr,
    )

    # core expected loss formula: el = pd * lgd * ead
    df["ead"] = np.round(df["amt_credit"] * ead_factor, 2)
    df["lgd"] = lgd
    df["expected_loss"] = np.round(df["pd_hat"] * df["lgd"] * df["ead"], 2)
    df["expected_loss_rate"] = np.round(df["expected_loss"] / df["amt_credit"], 4)

    # delegate interest, breakeven apr, and profit math to shared economics module
    df = compute_unit_economics(
        df=df,
        offered_apr=market_apr,
        cost_of_funds=cost_of_funds,
        opex_rate=opex_rate,
    )
    df["breakeven_apr"] = np.round(df["breakeven_apr"], 4)
    df["expected_net_profit"] = np.round(df["expected_net_profit"], 2)

    with get_connection() as conn:
        conn.register("econ_df_view", df)
        conn.execute("CREATE OR REPLACE TABLE mart_portfolio_economics AS SELECT * FROM econ_df_view;")

        q_summary = """
        SELECT
            decile_num,
            risk_decile,
            COUNT(*) AS borrowers,
            ROUND(AVG(credit_score), 0) AS avg_score,
            ROUND(AVG(pd_hat) * 100, 2) AS avg_pd_pct,
            ROUND(AVG(amt_credit), 0) AS avg_loan,
            ROUND(AVG(expected_loss), 0) AS avg_el,
            ROUND(AVG(breakeven_apr) * 100, 1) AS breakeven_apr_pct,
            ROUND(SUM(expected_net_profit) / 1e6, 2) AS total_exp_profit_m
        FROM mart_portfolio_economics
        WHERE split = 'test'
        GROUP BY decile_num, risk_decile
        ORDER BY decile_num;
        """
        print("\n=== out-of-sample unit economics by risk decile (baseline 32% apr) ===")
        print(conn.execute(q_summary).df().to_string(index=False))


if __name__ == "__main__":
    build_portfolio_economics()