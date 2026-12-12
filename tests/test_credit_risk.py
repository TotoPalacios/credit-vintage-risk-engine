import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH
from src.db import get_connection
from src.economics import compute_unit_economics
from src.scorecard import compute_ks, evaluate_scorecard_metrics, fit_woe_binning
from src.simulator import simulate_policy


def _sample_portfolio() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "sk_id_curr": [1, 2, 3],
            "split": ["test", "test", "test"],
            "target": [0, 0, 1],
            "amt_credit": [100_000.0, 100_000.0, 100_000.0],
            "amt_annuity": [5_000.0, 5_000.0, 5_000.0],
            "credit_to_income": [2.0, 3.0, 4.0],
            "pd_hat": [0.02, 0.10, 0.30],
            "credit_score": [640, 590, 520],
            "risk_decile": ["D1", "D6", "D10"],
            "decile_num": [1, 6, 10],
            "est_term_months": [24, 24, 24],
            "ead": [70_000.0, 70_000.0, 70_000.0],
            "lgd": [0.80, 0.80, 0.80],
            "expected_loss": [1_120.0, 5_600.0, 16_800.0],
            "breakeven_apr": [0.15, 0.25, 0.45],
        }
    )


def test_breakeven_apr_yields_zero_expected_profit() -> None:
    df = _sample_portfolio()
    base = compute_unit_economics(df, offered_apr=0.30, cost_of_funds=0.08, opex_rate=0.03)
    at_be = compute_unit_economics(df, offered_apr=base["breakeven_apr"], cost_of_funds=0.08, opex_rate=0.03)
    assert np.allclose(at_be["expected_net_profit"], 0.0, atol=1e-6)


def test_higher_pd_reduces_interest_survival_and_profit() -> None:
    df = _sample_portfolio()
    res = compute_unit_economics(df, offered_apr=0.32, cost_of_funds=0.08, opex_rate=0.03)
    assert res["interest_survival_factor"].is_monotonic_decreasing
    assert res["expected_net_profit"].is_monotonic_decreasing


def test_risk_based_pricing_cap_elasticity_and_adverse_selection() -> None:
    df = _sample_portfolio()
    sim, _ = simulate_policy(
        df=df,
        min_score_cutoff=500,
        pricing_mode="Risk-Based Pricing (Target Margin)",
        base_apr=0.30,
        target_margin=0.08,
        cost_of_funds=0.20,
        opex_rate=0.03,
        max_apr_cap=0.55,
        price_elasticity=4.0,
        adverse_selection_factor=1.5,
    )
    assert (sim["offered_apr"] <= 0.55 + 1e-9).all()
    # borrower with offered_apr > base_apr must have take_up < 1 and effective_pd > base pd
    high_apr_mask = sim["offered_apr"] > 0.30
    assert high_apr_mask.any()
    assert (sim.loc[high_apr_mask, "take_up_prob"] < 1.0).all()
    assert (sim.loc[high_apr_mask, "effective_pd"] > df.loc[high_apr_mask, "pd_hat"]).all()


def test_scorecard_metrics_perfect_separation() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    pd_hat = np.array([0.05, 0.10, 0.15, 0.20, 0.80, 0.85, 0.90, 0.95])
    metrics = evaluate_scorecard_metrics(y_true, pd_hat)
    assert compute_ks(y_true, pd_hat) == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["gini"] == pytest.approx(1.0)
    assert metrics["brier_score"] < 0.05


def test_woe_binning_enforces_monotonicity() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    x = rng.normal(0, 1, size=n)
    prob = 1.0 / (1.0 + np.exp(1.5 * x))
    y = pd.Series(rng.binomial(1, prob))
    df_train = pd.DataFrame({"score_proxy": x})

    spec, iv_summary = fit_woe_binning(df_train, y, num_cols=["score_proxy"], cat_cols=[], min_iv=0.02)
    assert bool(iv_summary.loc[0, "monotonic"]) is True
    assert "score_proxy" in spec


@pytest.mark.skipif(not DB_PATH.exists(), reason="DuckDB warehouse not built yet")
def test_sql_mart_invariants() -> None:
    with get_connection(read_only=True) as conn:
        # 1. roll-rate rows must sum to ~100%
        bad_roll_rows = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT contract_type, pricing_tier, status_t, SUM(transition_prob_pct) AS total_pct
                FROM mart_roll_rates
                GROUP BY 1, 2, 3
                HAVING ABS(SUM(transition_prob_pct) - 100.0) > 0.2
            )
            """
        ).fetchone()[0]
        assert bad_roll_rows == 0

        # 2. vintage ead default rate must be >= net loss rate
        bad_vintage_loss = conn.execute(
            """
            SELECT COUNT(*) FROM mart_vintage
            WHERE cum_ead_default_rate_pct + 1e-6 < cum_net_loss_rate_pct
            """
        ).fetchone()[0]
        assert bad_vintage_loss == 0

        # 3. within each cohort x product x tier, cumulative default rate must be non-decreasing
        # whenever the cohort denominator is unchanged (no intra-quarter censoring drop-off)
        non_mono_vintage = conn.execute(
            """
            WITH diffs AS (
                SELECT
                    originated_loans - LAG(originated_loans) OVER (
                        PARTITION BY origination_quarter, contract_type, pricing_tier
                        ORDER BY mob
                    ) AS loan_delta,
                    cum_default_rate_pct - LAG(cum_default_rate_pct) OVER (
                        PARTITION BY origination_quarter, contract_type, pricing_tier
                        ORDER BY mob
                    ) AS rate_delta
                FROM mart_vintage
            )
            SELECT COUNT(*) FROM diffs
            WHERE loan_delta = 0 AND rate_delta < -1e-6
            """
        ).fetchone()[0]
        assert non_mono_vintage == 0

        # 4. loan tape ead >= ultimate net loss, and non-defaulted loans have 0 ead
        bad_ead = conn.execute(
            """
            SELECT COUNT(*) FROM mart_loan_tape
            WHERE ead_at_default + 1e-6 < ultimate_loss_at_default
               OR (first_default_mob IS NULL AND ead_at_default <> 0.0)
            """
        ).fetchone()[0]
        assert bad_ead == 0