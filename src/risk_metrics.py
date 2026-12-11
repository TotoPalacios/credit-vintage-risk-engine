from pathlib import Path
import sys

# ensure project root is importable when running file directly via vs code play button
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from src.db import get_connection


def estimate_empirical_lgd_ead() -> tuple[float, float]:
    # estimate empirical ead factor and lgd from historical defaulted cash loans
    query = """
    WITH defaulted_loans AS (
        SELECT
            t.sk_id_prev,
            l.amt_credit,
            l.amt_annuity,
            l.term_months,
            MIN(t.months_balance) FILTER (WHERE t.dpd_bucket = '4_Default_90Plus') AS default_month_bal
        FROM mart_loan_tape t
        INNER JOIN stg_loans l
            ON t.sk_id_prev = l.sk_id_prev
        WHERE t.contract_type = 'Cash loans'
          AND t.first_default_mob IS NOT NULL
        GROUP BY t.sk_id_prev, l.amt_credit, l.amt_annuity, l.term_months
    ),
    payment_splits AS (
        SELECT
            d.sk_id_prev,
            d.amt_credit,
            d.amt_annuity,
            d.term_months,
            COALESCE(SUM(i.amt_paid) FILTER (WHERE i.last_paid_day <= d.default_month_bal * 30), 0.0) AS paid_before_default,
            COALESCE(SUM(i.amt_paid) FILTER (WHERE i.last_paid_day > d.default_month_bal * 30), 0.0) AS paid_after_default
        FROM defaulted_loans d
        LEFT JOIN stg_installments i
            ON d.sk_id_prev = i.sk_id_prev
        GROUP BY d.sk_id_prev, d.amt_credit, d.amt_annuity, d.term_months
    ),
    loan_severity AS (
        SELECT
            amt_credit,
            GREATEST(
                0.0,
                amt_credit - (paid_before_default * (amt_credit / NULLIF(amt_annuity * term_months, 0)))
            ) AS ead_amount,
            paid_after_default * (amt_credit / NULLIF(amt_annuity * term_months, 0)) AS recovered_principal
        FROM payment_splits
    )
    SELECT
        ROUND(SUM(ead_amount) / NULLIF(SUM(amt_credit), 0), 4) AS empirical_ead_factor,
        ROUND(
            1.0 - LEAST(1.0, SUM(recovered_principal) / NULLIF(SUM(ead_amount), 0)),
            4
        ) AS empirical_lgd
    FROM loan_severity
    WHERE ead_amount > 0;
    """
    with get_connection(read_only=True) as conn:
        res = conn.execute(query).fetchone()

    raw_ead_factor = float(res[0]) if res and res[0] is not None else 0.70
    raw_lgd = float(res[1]) if res and res[1] is not None else 0.75

    # bound parameters within realistic unsecured retail lending ranges
    ead_factor = float(np.clip(raw_ead_factor, 0.50, 0.90))
    lgd = float(np.clip(raw_lgd, 0.55, 0.85))
    return ead_factor, lgd


def estimate_term_months(amt_credit: np.ndarray, amt_annuity: np.ndarray, ref_apr: float = 0.30) -> np.ndarray:
    # infer loan term in months from credit and annuity using standard annuity formula
    monthly_rate = ref_apr / 12.0
    ratio = np.clip((amt_credit * monthly_rate) / np.maximum(amt_annuity, 1.0), 0.05, 0.95)
    months = -np.log(1.0 - ratio) / np.log(1.0 + monthly_rate)
    return np.clip(np.round(months, 0), 6, 60).astype(int)


def build_portfolio_economics(
    cost_of_funds: float = 0.08,
    opex_rate: float = 0.03,
    market_apr: float = 0.32,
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

    # compute average amortizing balance factor and minimum breakeven apr
    term_years = df["est_term_months"] / 12.0
    avg_balance_factor = (df["est_term_months"] + 1.0) / (2.0 * df["est_term_months"])
    annualized_el_on_avg_bal = df["expected_loss_rate"] / (term_years * avg_balance_factor)

    df["breakeven_apr"] = np.round(annualized_el_on_avg_bal + cost_of_funds + opex_rate, 4)

    # expected net profit at baseline market apr
    gross_interest_income = df["amt_credit"] * market_apr * term_years * avg_balance_factor
    funding_and_opex = df["amt_credit"] * (cost_of_funds + opex_rate) * term_years * avg_balance_factor
    df["expected_net_profit"] = np.round(gross_interest_income - funding_and_opex - df["expected_loss"], 2)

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