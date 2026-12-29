from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import db
from src.api import create_app
from src.config import DB_PATH
from src.db import get_connection, run_sql_file
from src.economics import compute_unit_economics
from src.risk_metrics import build_portfolio_economics
from src.scorecard import (
    compute_ks,
    evaluate_scorecard_metrics,
    fit_sign_constrained_logistic,
    fit_woe_binning,
    load_scorecard_artifact,
    run_scorecard_pipeline,
    score_applicant,
)
from src.simulator import load_portfolio_economics, simulate_policy
from src.stress_testing import (
    build_transition_matrix,
    compute_ifrs9_staging_pds,
    project_markov_pd,
    run_macro_stress_test,
)
from src.validation import (
    bootstrap_metric_cis,
    compute_csi,
    compute_psi,
    compute_swap_set,
    train_challenger_hgb,
)

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"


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


def _assert_sql_mart_invariants() -> None:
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
    # base pd_hat must remain intact while effective_pd reflects adverse selection
    assert np.allclose(sim["pd_hat"], df["pd_hat"])
    high_apr_mask = sim["offered_apr"] > 0.30
    assert high_apr_mask.any()
    assert (sim.loc[high_apr_mask, "take_up_prob"] < 1.0).all()
    assert (sim.loc[high_apr_mask, "effective_pd"] > sim.loc[high_apr_mask, "pd_hat"]).all()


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


def test_sign_constrained_logistic_drops_only_reversed_feature() -> None:
    rng = np.random.default_rng(7)
    n = 600
    good_woe = rng.normal(0, 1, size=n)
    bad_woe = rng.normal(0, 1, size=n)
    logits = -1.5 * good_woe + 1.2 * bad_woe
    y = pd.Series(rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))))
    X = pd.DataFrame({"good_woe": good_woe, "reversed_woe": bad_woe})

    model, kept = fit_sign_constrained_logistic(X, y, features=["good", "reversed"])
    assert kept == ["good"]
    assert float(model.coef_[0][0]) < 0.0

    with pytest.raises(ValueError):
        fit_sign_constrained_logistic(X, y, features=["reversed"])


def test_synthetic_end_to_end_pipeline_and_sql_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # run full sql + scorecard + economics pipeline on a tiny synthetic warehouse without kaggle csvs
    test_db = tmp_path / "synthetic_credit_risk.duckdb"
    monkeypatch.setattr(db, "DB_PATH", test_db)

    rng = np.random.default_rng(123)
    n_loans = 240
    ids = np.arange(1, n_loans + 1)
    ext2 = rng.uniform(0.1, 0.9, size=n_loans)
    ext3 = rng.uniform(0.1, 0.9, size=n_loans)
    default_prob = 1.0 / (1.0 + np.exp(3.5 * ext2 + 2.5 * ext3 - 1.8))
    targets = rng.binomial(1, default_prob)

    raw_app_train = pd.DataFrame(
        {
            "SK_ID_CURR": ids,
            "TARGET": targets,
            "NAME_CONTRACT_TYPE": "Cash loans",
            "AMT_INCOME_TOTAL": rng.uniform(80_000, 300_000, size=n_loans),
            "AMT_CREDIT": rng.uniform(100_000, 400_000, size=n_loans),
            "AMT_ANNUITY": rng.uniform(8_000, 25_000, size=n_loans),
            "AMT_GOODS_PRICE": rng.uniform(90_000, 380_000, size=n_loans),
            "DAYS_BIRTH": -rng.integers(22 * 365, 65 * 365, size=n_loans),
            "DAYS_EMPLOYED": -rng.integers(365, 15 * 365, size=n_loans),
            "EXT_SOURCE_1": rng.uniform(0.1, 0.9, size=n_loans),
            "EXT_SOURCE_2": ext2,
            "EXT_SOURCE_3": ext3,
            "NAME_EDUCATION_TYPE": rng.choice(["Higher education", "Secondary / secondary special"], size=n_loans),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Commercial associate"], size=n_loans),
        }
    )

    raw_prev_apps = pd.DataFrame(
        {
            "SK_ID_PREV": ids + 10_000,
            "SK_ID_CURR": ids,
            "NAME_CONTRACT_TYPE": "Cash loans",
            "NAME_CONTRACT_STATUS": "Approved",
            "DAYS_FIRST_DUE": -360,
            "AMT_CREDIT": 100_000.0,
            "AMT_ANNUITY": 10_000.0,
            "CNT_PAYMENT": 12,
        }
    )

    pos_rows = []
    inst_rows = []
    for i, prev_id in enumerate(raw_prev_apps["SK_ID_PREV"]):
        goes_bad = i < 25
        for mob in range(6):
            month_bal = -12 + mob
            if goes_bad and mob >= 3:
                dpd = 95 if mob >= 4 else 45
                status = "Active"
            else:
                dpd = 0
                status = "Completed" if mob == 5 else "Active"
            pos_rows.append(
                {
                    "SK_ID_PREV": int(prev_id),
                    "MONTHS_BALANCE": month_bal,
                    "SK_DPD": dpd,
                    "SK_DPD_DEF": dpd,
                    "CNT_INSTALMENT": 12,
                    "CNT_INSTALMENT_FUTURE": max(0, 12 - mob),
                    "NAME_CONTRACT_STATUS": status,
                }
            )
            paid = 2_000.0 if (goes_bad and mob >= 4) else 10_000.0
            inst_rows.append(
                {
                    "SK_ID_PREV": int(prev_id),
                    "NUM_INSTALMENT_NUMBER": mob + 1,
                    "NUM_INSTALMENT_VERSION": 1,
                    "DAYS_INSTALMENT": month_bal * 30,
                    "DAYS_ENTRY_PAYMENT": month_bal * 30,
                    "AMT_INSTALMENT": 10_000.0,
                    "AMT_PAYMENT": paid,
                }
            )

    with get_connection() as conn:
        conn.register("v_app", raw_app_train)
        conn.execute("CREATE OR REPLACE TABLE raw_app_train AS SELECT * FROM v_app")
        conn.register("v_prev", raw_prev_apps)
        conn.execute("CREATE OR REPLACE TABLE raw_prev_apps AS SELECT * FROM v_prev")
        conn.register("v_pos", pd.DataFrame(pos_rows))
        conn.execute("CREATE OR REPLACE TABLE raw_pos_cash AS SELECT * FROM v_pos")
        conn.register("v_inst", pd.DataFrame(inst_rows))
        conn.execute("CREATE OR REPLACE TABLE raw_installments AS SELECT * FROM v_inst")

    for sql_name in ("01_staging.sql", "02_loan_tape.sql", "03_risk_marts.sql", "04_scoring_features.sql"):
        run_sql_file(SQL_DIR / sql_name)

    _assert_sql_mart_invariants()
    artifact_path = tmp_path / "scorecard_artifact.json"
    run_scorecard_pipeline(artifact_path=artifact_path)
    build_portfolio_economics()

    df_test = load_portfolio_economics(split="test")
    assert len(df_test) > 0
    _, kpis = simulate_policy(df_test, min_score_cutoff=500)
    assert kpis["total_borrowers"] == len(df_test)

    # verify P1 challenger, swap-set, psi, ifrs9 markov staging, and macro stress test on synthetic warehouse
    with get_connection(read_only=True) as conn:
        scoring_df = conn.execute("SELECT * FROM mart_scoring_dataset").df()
        scored_df = conn.execute("SELECT sk_id_curr, split, pd_hat, credit_score FROM mart_scored_borrowers").df()
        roll_df = conn.execute("SELECT * FROM mart_roll_rates").df()

    merged = scoring_df.merge(scored_df, on="sk_id_curr")
    tr_df = merged[merged["split"] == "train"]
    te_df = merged[merged["split"] == "test"].copy()

    # verify P2 json artifact parity with batch predictions and fastapi /v1/underwrite
    artifact = load_scorecard_artifact(artifact_path)
    sample_row = te_df.iloc[0].to_dict()
    live = score_applicant(sample_row, artifact, top_n_reasons=3)
    assert live["pd_hat"] == pytest.approx(float(sample_row["pd_hat"]), abs=1e-5)
    assert live["credit_score"] == int(sample_row["credit_score"])
    assert len(live["reason_codes"]) >= 1

    client = TestClient(create_app(artifact_path=artifact_path))
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_loaded": True}

    features_payload = {k: (None if pd.isna(v) else v) for k, v in sample_row.items() if k in artifact["selected_features"]}
    res_ok = client.post(
        "/v1/underwrite",
        json={
            "amt_credit": 100_000.0,
            "est_term_months": 24,
            "features": features_payload,
            "min_score_cutoff": 300,
            "haircut_upper_score": 900,
            "limit_haircut_factor": 0.6,
        },
    )
    assert res_ok.status_code == 200
    body = res_ok.json()
    assert body["decision"] == "APPROVED_WITH_HAIRCUT"
    assert body["approved_credit_limit"] == pytest.approx(60_000.0)
    assert len(body["reason_codes"]) >= 1

    res_declined = client.post(
        "/v1/underwrite",
        json={"amt_credit": 100_000.0, "features": features_payload, "min_score_cutoff": 900},
    )
    assert res_declined.status_code == 200
    assert res_declined.json()["decision"] == "DECLINED"
    assert res_declined.json()["approved_credit_limit"] == 0.0

    chal_pd, chal_metrics = train_challenger_hgb(tr_df, te_df)
    assert 0.0 <= chal_metrics["roc_auc"] <= 1.0
    te_df["chal_pd"] = chal_pd
    swap = compute_swap_set(te_df, champ_pd_col="pd_hat", challenger_pd_col="chal_pd", approval_rate=0.75)
    assert int(swap["borrowers"].sum()) == len(te_df)

    ifrs9 = compute_ifrs9_staging_pds(roll_df, lifetime_months=24)
    assert (ifrs9["pd_lifetime_pct"] >= ifrs9["pd_12m_pct"] - 1e-6).all()

    stress = run_macro_stress_test(df_test, min_score_cutoff=500)
    assert list(stress["scenario"]) == ["Base", "Adverse", "Severely Adverse"]
    assert stress["expected_loss_m"].is_monotonic_increasing


def test_credit_limit_haircut_reduces_volume_and_el() -> None:
    df = _sample_portfolio()
    _, base_kpis = simulate_policy(df, min_score_cutoff=500)
    _, hc_kpis = simulate_policy(
        df,
        min_score_cutoff=500,
        haircut_score_band=(500, 600),
        limit_haircut_factor=0.5,
    )
    assert hc_kpis["approved_loans"] == base_kpis["approved_loans"]
    assert hc_kpis["approved_volume"] < base_kpis["approved_volume"]
    assert hc_kpis["expected_loss"] < base_kpis["expected_loss"]


def test_psi_and_csi_detect_distribution_shift() -> None:
    rng = np.random.default_rng(10)
    base = rng.normal(600, 40, size=1000)
    same = rng.normal(600, 40, size=1000)
    shifted = rng.normal(520, 40, size=1000)

    assert compute_psi(base, same) < 0.10
    assert compute_psi(base, shifted) >= 0.25

    csi_df = compute_csi(
        pd.DataFrame({"score": base}),
        pd.DataFrame({"score": shifted}),
        features=["score"],
    )
    assert csi_df.loc[0, "status"] == "Drift"


def test_swap_set_matched_approval_and_better_challenger() -> None:
    df = pd.DataFrame(
        {
            "target": [0, 0, 0, 1, 0, 1, 1, 1, 0, 1],
            "champ_pd": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80],
            "chal_pd": [0.05, 0.10, 0.15, 0.65, 0.20, 0.30, 0.40, 0.50, 0.18, 0.80],
            "expected_net_profit": [500, 450, 400, -1000, 350, -800, -900, -950, 300, -1200],
        }
    )
    swap = compute_swap_set(df, "champ_pd", "chal_pd", approval_rate=0.50).set_index("segment")
    assert int(swap["borrowers"].sum()) == len(df)
    assert swap.loc["Swap-In", "borrowers"] == swap.loc["Swap-Out", "borrowers"]
    assert swap.loc["Swap-In", "realized_default_rate_pct"] < swap.loc["Swap-Out", "realized_default_rate_pct"]


def test_bootstrap_cis_bracket_point_estimate() -> None:
    rng = np.random.default_rng(99)
    n = 300
    x = rng.normal(0, 1, size=n)
    p = 1.0 / (1.0 + np.exp(-1.5 * x))
    y = rng.binomial(1, p)
    cis = bootstrap_metric_cis(y, p, n_boot=60, seed=42)
    assert cis["roc_auc"][0] < cis["roc_auc"][1]
    assert 0.5 < cis["roc_auc"][0] <= 1.0


def test_markov_pd_projection_and_macro_stress_monotonicity() -> None:
    roll = pd.DataFrame(
        [
            {"status_t": "0_Current", "status_t1": "0_Current", "transition_prob_pct": 92.0},
            {"status_t": "0_Current", "status_t1": "1_DPD_1_30", "transition_prob_pct": 5.0},
            {"status_t": "0_Current", "status_t1": "5_Paid_Off", "transition_prob_pct": 3.0},
            {"status_t": "1_DPD_1_30", "status_t1": "0_Current", "transition_prob_pct": 55.0},
            {"status_t": "1_DPD_1_30", "status_t1": "1_DPD_1_30", "transition_prob_pct": 25.0},
            {"status_t": "1_DPD_1_30", "status_t1": "2_DPD_31_60", "transition_prob_pct": 20.0},
            {"status_t": "2_DPD_31_60", "status_t1": "1_DPD_1_30", "transition_prob_pct": 20.0},
            {"status_t": "2_DPD_31_60", "status_t1": "3_DPD_61_90", "transition_prob_pct": 80.0},
            {"status_t": "3_DPD_61_90", "status_t1": "4_Default_90Plus", "transition_prob_pct": 90.0},
            {"status_t": "3_DPD_61_90", "status_t1": "2_DPD_31_60", "transition_prob_pct": 10.0},
            {"status_t": "4_Default_90Plus", "status_t1": "6_Write_Off_Exit", "transition_prob_pct": 100.0},
        ]
    )
    mat = build_transition_matrix(roll)
    assert np.allclose(mat.sum(axis=1), 1.0)
    pd_12 = project_markov_pd(mat, 12)
    pd_24 = project_markov_pd(mat, 24)
    assert (pd_24 >= pd_12 - 1e-9).all()
    assert pd_12["2_DPD_31_60"] > pd_12["0_Current"]

    df = _sample_portfolio()
    stress = run_macro_stress_test(df, min_score_cutoff=500)
    assert stress["expected_loss_m"].is_monotonic_increasing
    assert stress["expected_net_profit_m"].is_monotonic_decreasing


@pytest.mark.skipif(not DB_PATH.exists(), reason="DuckDB warehouse not built yet")
def test_sql_mart_invariants() -> None:
    _assert_sql_mart_invariants()