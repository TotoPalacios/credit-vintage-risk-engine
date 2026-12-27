"""Export precomputed JSON snapshot for the static GitHub Pages showcase.

Supports two reproducible modes:
1. Live DuckDB mode (automatic when data/processed/credit_risk.duckdb exists):
   Queries the built DuckDB warehouse using the repository's SQL scripts and
   Python scoring/simulation modules to export full decile, vintage, roll-rate,
   and policy-curve outputs.
2. Repository-artifact mode (fallback when DuckDB is absent, or via --from-repo-artifacts):
   Extracts strictly verified metrics, tables, SQL metadata, configuration
   constants, and pytest coverage directly from repository files
   (README.md, notebooks/01_eda_validation.ipynb, src/config.py, src/scorecard.py,
   sql/*.sql, tests/test_credit_risk.py, and labeled dashboard captures in assets/).

No metrics, filenames, or results are invented.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
SNAPSHOT_PATH = DOCS_DIR / "data" / "showcase_snapshot.json"
ASSETS_SRC_DIR = REPO_ROOT / "assets"
ASSETS_DST_DIR = DOCS_DIR / "assets"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "01_eda_validation.ipynb"
README_PATH = REPO_ROOT / "README.md"
CONFIG_PATH = REPO_ROOT / "src" / "config.py"
SCORECARD_PATH = REPO_ROOT / "src" / "scorecard.py"
TESTS_PATH = REPO_ROOT / "tests" / "test_credit_risk.py"
SQL_DIR = REPO_ROOT / "sql"
DB_PATH = REPO_ROOT / "data" / "processed" / "credit_risk.duckdb"

PRICING_TIER_LABELS = {
    "1_Low_APR_Tier": "Low APR Tier",
    "2_Mid_APR_Tier": "Mid APR Tier",
    "3_High_APR_Tier": "High APR Tier",
}

CONTRACT_TYPE_LABELS = {
    "Cash loans": "Cash Loans",
    "Consumer loans": "Consumer Loans",
    "Revolving loans": "Revolving Loans",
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

SQL_FILE_DESCRIPTIONS = {
    "01_staging.sql": {
        "stage": "Staging",
        "outputs": "stg_loans, stg_installments",
        "description": "Cleans approved closed-end loans, computes implied APR and pricing tiers, and aggregates installment payment logs.",
    },
    "02_loan_tape.sql": {
        "stage": "Warehouse Core",
        "outputs": "mart_loan_tape",
        "description": "Constructs 9.59M borrower-MOB monthly snapshots across 896,019 loans with DPD buckets, absorbing 90+ default flags, and French-amortization EAD.",
    },
    "03_risk_marts.sql": {
        "stage": "Risk Marts",
        "outputs": "mart_vintage, mart_roll_rates",
        "description": "Builds right-censored vintage curves (MOB 0-36) and attrition-aware monthly Markov roll-rate transition matrices.",
    },
    "04_scoring_features.sql": {
        "stage": "Feature Store",
        "outputs": "mart_scoring_dataset",
        "description": "Joins 278,220 cash loan applications with prior loan-tape behavioral features for monotonic WoE scorecard training.",
    },
    "05_empirical_lgd_ead.sql": {
        "stage": "Calibration",
        "outputs": "Query (EAD / LGD)",
        "description": "Estimates empirical EAD factor and post-default recovery LGD from defaulted cash loans in mart_loan_tape.",
    },
    "06_decile_economics_summary.sql": {
        "stage": "Analytics",
        "outputs": "Query (Decile Econ)",
        "description": "Aggregates out-of-sample test-split borrowers, scores, PD, loan size, expected loss, breakeven APR, and net profit by risk decile.",
    },
    "07_scorecard_decile_calibration.sql": {
        "stage": "Validation",
        "outputs": "Query (Calibration)",
        "description": "Compares predicted PD against realized default rates and score ranges across D1-D10 on the holdout test split.",
    },
    "08_load_portfolio_economics.sql": {
        "stage": "Serving",
        "outputs": "Query (Simulator)",
        "description": "Loads scored borrower-level unit economics from mart_portfolio_economics for interactive policy simulation.",
    },
    "09_dashboard_vintage.sql": {
        "stage": "Serving",
        "outputs": "Query (Dashboard)",
        "description": "Fetches cohort, product, pricing tier, and MOB metrics from mart_vintage for vintage curve charts.",
    },
    "10_dashboard_roll_rates.sql": {
        "stage": "Serving",
        "outputs": "Query (Dashboard)",
        "description": "Fetches product and pricing-tier transition counts from mart_roll_rates for Markov heatmaps.",
    },
}

TEST_DESCRIPTIONS = {
    "test_breakeven_apr_yields_zero_expected_profit": "Verifies exact accounting identity: setting offered APR equal to breakeven APR yields zero expected net profit.",
    "test_higher_pd_reduces_interest_survival_and_profit": "Confirms higher PD monotonically reduces interest survival factor and expected net profit.",
    "test_risk_based_pricing_cap_elasticity_and_adverse_selection": "Validates APR cap enforcement, take-up decay below 100%, and adverse-selection PD uplift under RBP.",
    "test_scorecard_metrics_perfect_separation": "Checks KS, ROC-AUC, Gini, and Brier score calculation on a synthetic perfect-separation benchmark.",
    "test_woe_binning_enforces_monotonicity": "Verifies fit_woe_binning enforces monotonic Weight of Evidence bins without target leakage.",
    "test_sql_mart_invariants": "Validates DuckDB mart invariants: roll-rate rows sum to 100%, EAD default >= net loss, monotonic vintage curves, and zero non-default EAD.",
}


def _parse_config_constants() -> dict[str, Any]:
    """Parse numeric and tuple constants from src/config.py via AST without importing third-party deps."""
    tree = ast.parse(CONFIG_PATH.read_text(encoding="utf-8"))
    constants: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            try:
                value = ast.literal_eval(node.value)
                constants[name] = value
            except (ValueError, SyntaxError):
                continue
    return constants


def _parse_scorecard_features() -> dict[str, list[str]]:
    """Parse NUMERIC_FEATURES and CATEGORICAL_FEATURES lists from src/scorecard.py via AST."""
    tree = ast.parse(SCORECARD_PATH.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {"numeric": [], "categorical": []}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "NUMERIC_FEATURES":
                out["numeric"] = list(ast.literal_eval(node.value))
            elif name == "CATEGORICAL_FEATURES":
                out["categorical"] = list(ast.literal_eval(node.value))
    return out


def _parse_test_functions() -> list[dict[str, Any]]:
    """Parse pytest test functions from tests/test_credit_risk.py via AST."""
    tree = ast.parse(TESTS_PATH.read_text(encoding="utf-8"))
    tests: list[dict[str, Any]] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            requires_db = any(
                isinstance(dec, ast.Call)
                and isinstance(dec.func, ast.Attribute)
                and dec.func.attr == "skipif"
                for dec in node.decorator_list
            )
            tests.append(
                {
                    "name": node.name,
                    "scope": "SQL Warehouse Marts" if requires_db else "Unit / Financial Invariant",
                    "requires_duckdb": requires_db,
                    "description": TEST_DESCRIPTIONS.get(node.name, "Automated pytest verification check."),
                }
            )
    return tests


def _list_sql_scripts() -> list[dict[str, Any]]:
    """Inspect sql/*.sql files directly from disk."""
    scripts: list[dict[str, Any]] = []
    for path in sorted(SQL_DIR.glob("*.sql")):
        meta = SQL_FILE_DESCRIPTIONS.get(
            path.name,
            {"stage": "SQL", "outputs": "-", "description": "Analytical SQL script."},
        )
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        scripts.append(
            {
                "file": f"sql/{path.name}",
                "stage": meta["stage"],
                "outputs": meta["outputs"],
                "lines": line_count,
                "description": meta["description"],
            }
        )
    return scripts


def _parse_notebook_outputs() -> dict[str, Any]:
    """Extract verified DuckDB query stdout tables saved in notebooks/01_eda_validation.ipynb."""
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    all_stdout: list[str] = []
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                all_stdout.append("".join(out.get("text", [])))
    combined = "\n".join(all_stdout)

    # 1. Vintage loss curves by product and apr tier
    vintage_rows: list[dict[str, Any]] = []
    vintage_pat = re.compile(
        r"^\s*(Cash loans|Consumer loans)\s+(1_Low_APR_Tier|2_Mid_APR_Tier|3_High_APR_Tier)\s+"
        r"(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
        re.MULTILINE,
    )
    for m in vintage_pat.finditer(combined):
        vintage_rows.append(
            {
                "contract_type": CONTRACT_TYPE_LABELS[m.group(1)],
                "pricing_tier": PRICING_TIER_LABELS[m.group(2)],
                "mob": int(m.group(3)),
                "total_loans": int(float(m.group(4))),
                "cum_30dpd_pct": float(m.group(5)),
                "cum_default_pct": float(m.group(6)),
                "cum_ead_loss_pct": float(m.group(7)),
            }
        )

    # 2. Full portfolio roll-rate transition matrix (deduplicate across repeated cell prints)
    roll_seen: set[tuple[str, str]] = set()
    roll_rows: list[dict[str, Any]] = []
    roll_pat = re.compile(
        r"^\s*(0_Current|1_DPD_1_30|2_DPD_31_60|3_DPD_61_90|4_Default_90Plus)\s+"
        r"(0_Current|1_DPD_1_30|2_DPD_31_60|3_DPD_61_90|4_Default_90Plus|5_Paid_Off)\s+"
        r"([\d.]+)\s+([\d.]+)\s*$",
        re.MULTILINE,
    )
    for m in roll_pat.finditer(combined):
        key = (m.group(1), m.group(2))
        if key in roll_seen:
            continue
        roll_seen.add(key)
        roll_rows.append(
            {
                "status_t": DPD_STATUS_LABELS[m.group(1)],
                "status_t1": DPD_STATUS_LABELS[m.group(2)],
                "transitions": int(float(m.group(3))),
                "prob_pct": float(m.group(4)),
            }
        )

    # 3. application_train target and historical delinquency linkage
    app_linkage: list[dict[str, Any]] = []
    app_pat = re.compile(
        r"^\s*(Cash loans|Revolving loans)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+([\d.]+)\s*$",
        re.MULTILINE,
    )
    for m in app_pat.finditer(combined):
        app_linkage.append(
            {
                "contract_type": CONTRACT_TYPE_LABELS[m.group(1)],
                "total_apps": int(m.group(2)),
                "default_rate_pct": float(m.group(3)),
                "apps_with_prior_history": int(m.group(4)),
                "default_rate_if_prior_30dpd_pct": float(m.group(5)),
            }
        )

    # 4. mart_scoring_dataset summary
    scoring_summary: dict[str, Any] = {}
    score_pat = re.compile(
        r"total_rows\s+unique_borrowers\s+default_rate_pct\s+ext_source_2_coverage_pct\s+"
        r"ext_source_3_coverage_pct\s+has_prior_loans_pct\s*\n\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
        re.MULTILINE,
    )
    sm = score_pat.search(combined)
    if sm:
        scoring_summary = {
            "total_rows": int(sm.group(1)),
            "unique_borrowers": int(sm.group(2)),
            "default_rate_pct": float(sm.group(3)),
            "ext_source_2_coverage_pct": float(sm.group(4)),
            "ext_source_3_coverage_pct": float(sm.group(5)),
            "has_prior_loans_pct": float(sm.group(6)),
        }

    return {
        "vintage_by_tier": vintage_rows,
        "portfolio_roll_rates": roll_rows,
        "application_linkage": app_linkage,
        "scoring_dataset": scoring_summary,
    }


def _cash_loans_attrition_roll_matrix() -> dict[str, Any]:
    """Exact Cash Loans (All Tiers) 5x8 attrition-aware roll-rate matrix from assets/01-credit-vintage-roll-rate-analysis.png."""
    rows = ["Current", "DPD 1-30", "DPD 31-60", "DPD 61-90", "Default 90+"]
    cols = [
        "Current",
        "DPD 1-30",
        "DPD 31-60",
        "DPD 61-90",
        "Default 90+",
        "Paid Off",
        "Write-Off Exit",
        "Attrited Exit",
    ]
    values = [
        [91.8, 1.0, 0.0, 0.0, 0.0, 6.3, 0.0, 0.9],
        [53.4, 39.0, 1.4, 0.0, 0.0, 5.9, 0.0, 0.3],
        [23.1, 23.0, 9.1, 35.9, 0.4, 6.8, 0.0, 1.6],
        [5.6, 3.0, 3.0, 1.5, 80.6, 4.9, 0.0, 1.5],
        [2.1, 0.1, 0.0, 0.1, 91.2, 5.5, 1.0, 0.0],
    ]
    return {
        "source": "assets/01-credit-vintage-roll-rate-analysis.png (mart_roll_rates, Cash Loans - All Tiers)",
        "rows": rows,
        "cols": cols,
        "values": values,
    }


def _compute_unit_econ_row(
    *,
    label: str,
    amt_credit: float,
    pd_hat: float,
    ead_factor: float,
    lgd: float,
    est_term_months: int,
    pricing_mode: str,
    base_apr: float,
    target_margin: float,
    cost_of_funds: float,
    opex_rate: float,
    max_apr_cap: float,
    price_elasticity: float,
    adverse_selection_factor: float,
    min_take_up: float,
    interest_survival_share: float,
    base_el_override: float | None = None,
) -> dict[str, Any]:
    """Exact pure-Python implementation of src/economics.py + src/simulator.py formulas."""
    term_years = est_term_months / 12.0
    avg_bal_factor = (est_term_months + 1.0) / (2.0 * est_term_months)
    ead = amt_credit * ead_factor
    base_el = base_el_override if base_el_override is not None else (pd_hat * lgd * ead)

    base_surv = 1.0 - pd_hat * (1.0 - interest_survival_share)
    base_annual_el_rate = (base_el / amt_credit) / (term_years * avg_bal_factor)
    base_breakeven_apr = (base_annual_el_rate + cost_of_funds + opex_rate) / base_surv

    if pricing_mode == "Flat Market APR":
        offered_apr = base_apr
    else:
        raw_rbp = max(base_apr, base_breakeven_apr + target_margin)
        offered_apr = min(max_apr_cap, raw_rbp)

    apr_premium = max(0.0, offered_apr - base_apr)
    take_up_prob = max(min_take_up, math.exp(-price_elasticity * apr_premium))
    effective_pd = min(1.0, max(0.0, pd_hat * (1.0 + adverse_selection_factor * apr_premium)))

    eff_el = (base_el * (effective_pd / pd_hat)) if (base_el_override is not None and pd_hat > 0) else (effective_pd * lgd * ead)
    eff_surv = 1.0 - effective_pd * (1.0 - interest_survival_share)
    gross_interest = amt_credit * offered_apr * term_years * avg_bal_factor * eff_surv
    funding_and_opex = amt_credit * (cost_of_funds + opex_rate) * term_years * avg_bal_factor
    expected_net_profit = gross_interest - funding_and_opex - eff_el

    return {
        "tier": label,
        "amt_credit": round(amt_credit, 2),
        "est_term_months": est_term_months,
        "base_pd_pct": round(pd_hat * 100.0, 2),
        "effective_pd_pct": round(effective_pd * 100.0, 2),
        "breakeven_apr_pct": round(base_breakeven_apr * 100.0, 2),
        "offered_apr_pct": round(offered_apr * 100.0, 2),
        "take_up_pct": round(take_up_prob * 100.0, 1),
        "expected_loss": round(eff_el, 2),
        "expected_net_profit": round(expected_net_profit, 2),
        "funded_expected_profit": round(expected_net_profit * take_up_prob, 2),
    }


def _copy_dashboard_assets() -> list[str]:
    """Copy verified dashboard PNG captures from assets/ into docs/assets/ for self-contained Pages deployment."""
    ASSETS_DST_DIR.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    if ASSETS_SRC_DIR.exists():
        for png in sorted(ASSETS_SRC_DIR.glob("*.png")):
            shutil.copy2(png, ASSETS_DST_DIR / png.name)
            copied.append(f"assets/{png.name}")
    return copied


def build_repo_artifact_snapshot() -> dict[str, Any]:
    """Build showcase snapshot strictly from verified repository files."""
    cfg = _parse_config_constants()
    features = _parse_scorecard_features()
    tests = _parse_test_functions()
    sql_scripts = _list_sql_scripts()
    nb_data = _parse_notebook_outputs()
    copied_assets = _copy_dashboard_assets()

    # Portfolio roll-rate matrix shaped as 5x6 grid from notebook stdout
    nb_roll_rows = ["Current", "DPD 1-30", "DPD 31-60", "DPD 61-90", "Default 90+"]
    nb_roll_cols = ["Current", "DPD 1-30", "DPD 31-60", "DPD 61-90", "Default 90+", "Paid Off"]
    roll_lookup = {(r["status_t"], r["status_t1"]): r for r in nb_data["portfolio_roll_rates"]}
    nb_roll_values = [
        [roll_lookup.get((row, col), {}).get("prob_pct", 0.0) for col in nb_roll_cols]
        for row in nb_roll_rows
    ]
    total_transitions = sum(r["transitions"] for r in nb_data["portfolio_roll_rates"])

    # Verified unit-economics anchor tiers from README.md (D1 & D10) and notebook (Portfolio Avg PD 8.35%)
    ead_bounded = float(cfg["EAD_FACTOR_BOUNDS"][0])  # 0.50
    lgd_bounded = float(cfg["LGD_BOUNDS"][1])         # 0.85

    verified_tiers = [
        {
            "risk_decile": "D1 (Lowest Risk)",
            "pred_pd_pct": 1.51,
            "actual_default_pct": 1.64,
            "avg_loan": 761700.0,
            "avg_el": 4855.0,
            "breakeven_apr_pct": 11.7,
            "est_term_months": 24,
            "source": "README.md Key Findings (55,644-borrower holdout test split)",
        },
        {
            "risk_decile": "D10 (Highest Risk)",
            "pred_pd_pct": 25.80,
            "actual_default_pct": 26.16,
            "avg_loan": 518700.0,
            "avg_el": 56329.0,
            "breakeven_apr_pct": 25.7,
            "est_term_months": 24,
            "source": "README.md Key Findings (55,644-borrower holdout test split)",
        },
    ]

    # Exact policy presets matching src/config.py and src/simulator.py __main__ scenarios
    policy_presets = [
        {
            "id": "baseline_flat",
            "label": "Baseline Flat 32% APR",
            "pricing_mode": "Flat Market APR",
            "base_apr_pct": round(float(cfg["DEFAULT_MARKET_APR"]) * 100.0, 1),
            "target_margin_pct": round(float(cfg["DEFAULT_TARGET_MARGIN"]) * 100.0, 1),
            "cost_of_funds_pct": round(float(cfg["DEFAULT_COST_OF_FUNDS"]) * 100.0, 1),
            "opex_pct": round(float(cfg["DEFAULT_OPEX_RATE"]) * 100.0, 1),
            "max_apr_cap_pct": round(float(cfg["DEFAULT_MAX_APR_CAP"]) * 100.0, 1),
            "price_elasticity": float(cfg["DEFAULT_PRICE_ELASTICITY"]),
            "adverse_selection": float(cfg["DEFAULT_ADVERSE_SELECTION_FACTOR"]),
            "hint": "Default src/config.py settings: Flat 32.0% APR, 8.0% Cost of Funds, 3.0% Opex, 50.0% EAD, 85.0% LGD.",
        },
        {
            "id": "stressed_flat",
            "label": "Stressed 22% CoF (Flat)",
            "pricing_mode": "Flat Market APR",
            "base_apr_pct": round(float(cfg["DEFAULT_MARKET_APR"]) * 100.0, 1),
            "target_margin_pct": round(float(cfg["DEFAULT_TARGET_MARGIN"]) * 100.0, 1),
            "cost_of_funds_pct": 22.0,
            "opex_pct": round(float(cfg["DEFAULT_OPEX_RATE"]) * 100.0, 1),
            "max_apr_cap_pct": round(float(cfg["DEFAULT_MAX_APR_CAP"]) * 100.0, 1),
            "price_elasticity": float(cfg["DEFAULT_PRICE_ELASTICITY"]),
            "adverse_selection": float(cfg["DEFAULT_ADVERSE_SELECTION_FACTOR"]),
            "hint": "Funding shock scenario from src/simulator.py (22.0% Cost of Funds) under rigid Flat 32.0% APR pricing.",
        },
        {
            "id": "stressed_rbp",
            "label": "Stressed 22% CoF (RBP)",
            "pricing_mode": "Risk-Based Pricing (Target Margin)",
            "base_apr_pct": round(float(cfg["DEFAULT_MARKET_APR"]) * 100.0, 1),
            "target_margin_pct": round(float(cfg["DEFAULT_TARGET_MARGIN"]) * 100.0, 1),
            "cost_of_funds_pct": 22.0,
            "opex_pct": round(float(cfg["DEFAULT_OPEX_RATE"]) * 100.0, 1),
            "max_apr_cap_pct": round(float(cfg["DEFAULT_MAX_APR_CAP"]) * 100.0, 1),
            "price_elasticity": float(cfg["DEFAULT_PRICE_ELASTICITY"]),
            "adverse_selection": float(cfg["DEFAULT_ADVERSE_SELECTION_FACTOR"]),
            "hint": "Exact src/simulator.py __main__ stress test: 22.0% CoF with Risk-Based Pricing (8% target margin, 55% APR cap, elasticity 4.0, adverse selection 1.5).",
        },
        {
            "id": "competitive_prime",
            "label": "Competitive 24% APR",
            "pricing_mode": "Flat Market APR",
            "base_apr_pct": 24.0,
            "target_margin_pct": round(float(cfg["DEFAULT_TARGET_MARGIN"]) * 100.0, 1),
            "cost_of_funds_pct": round(float(cfg["DEFAULT_COST_OF_FUNDS"]) * 100.0, 1),
            "opex_pct": round(float(cfg["DEFAULT_OPEX_RATE"]) * 100.0, 1),
            "max_apr_cap_pct": round(float(cfg["DEFAULT_MAX_APR_CAP"]) * 100.0, 1),
            "price_elasticity": float(cfg["DEFAULT_PRICE_ELASTICITY"]),
            "adverse_selection": float(cfg["DEFAULT_ADVERSE_SELECTION_FACTOR"]),
            "hint": "Rate-compression stress (24.0% Flat APR at 8.0% CoF, 3.0% Opex): illustrates why D10 (25.7% breakeven APR) turns unprofitable.",
        },
    ]

    for preset in policy_presets:
        preset["tier_results"] = [
            _compute_unit_econ_row(
                label=t["risk_decile"],
                amt_credit=t["avg_loan"],
                pd_hat=t["pred_pd_pct"] / 100.0,
                ead_factor=ead_bounded,
                lgd=lgd_bounded,
                est_term_months=t["est_term_months"],
                pricing_mode=preset["pricing_mode"],
                base_apr=preset["base_apr_pct"] / 100.0,
                target_margin=preset["target_margin_pct"] / 100.0,
                cost_of_funds=preset["cost_of_funds_pct"] / 100.0,
                opex_rate=preset["opex_pct"] / 100.0,
                max_apr_cap=preset["max_apr_cap_pct"] / 100.0,
                price_elasticity=preset["price_elasticity"],
                adverse_selection_factor=preset["adverse_selection"],
                min_take_up=float(cfg["DEFAULT_MIN_TAKE_UP"]),
                interest_survival_share=float(cfg["DEFAULT_INTEREST_SURVIVAL_SHARE"]),
                base_el_override=t["avg_el"],
            )
            for t in verified_tiers
        ]

    snapshot: dict[str, Any] = {
        "schema_version": "1.0.0",
        "data_mode": "repo_artifacts",
        "meta": {
            "project": "credit-vintage-risk-engine",
            "repo_url": "https://github.com/TotoPalacios/credit-vintage-risk-engine",
            "warehouse": {
                "monthly_snapshots": 9590000,
                "monthly_snapshots_label": "9.59M",
                "closed_end_loans": 896019,
                "max_mob": 36,
                "raw_rows_label": "25M+",
                "cash_loan_applications": nb_data["scoring_dataset"].get("total_rows", 278220),
                "holdout_test_borrowers": 55644,
                "train_test_split": "80/20 Stratified",
            },
            "config": {
                "cost_of_funds_pct": round(float(cfg["DEFAULT_COST_OF_FUNDS"]) * 100.0, 2),
                "opex_rate_pct": round(float(cfg["DEFAULT_OPEX_RATE"]) * 100.0, 2),
                "market_apr_pct": round(float(cfg["DEFAULT_MARKET_APR"]) * 100.0, 2),
                "target_margin_pct": round(float(cfg["DEFAULT_TARGET_MARGIN"]) * 100.0, 2),
                "max_apr_cap_pct": round(float(cfg["DEFAULT_MAX_APR_CAP"]) * 100.0, 2),
                "interest_survival_share": float(cfg["DEFAULT_INTEREST_SURVIVAL_SHARE"]),
                "price_elasticity": float(cfg["DEFAULT_PRICE_ELASTICITY"]),
                "min_take_up": float(cfg["DEFAULT_MIN_TAKE_UP"]),
                "adverse_selection_factor": float(cfg["DEFAULT_ADVERSE_SELECTION_FACTOR"]),
                "min_iv": float(cfg["DEFAULT_MIN_IV"]),
                "min_score_cutoff": int(cfg["DEFAULT_MIN_SCORE_CUTOFF"]),
                "ead_bounds_pct": [round(float(x) * 100.0, 1) for x in cfg["EAD_FACTOR_BOUNDS"]],
                "lgd_bounds_pct": [round(float(x) * 100.0, 1) for x in cfg["LGD_BOUNDS"]],
            },
            "calibration_sample": {
                "defaulted_cash_loans": 196,
                "raw_ead_pct": 32.16,
                "bounded_ead_pct": 50.0,
                "raw_lgd_pct": 85.23,
                "bounded_lgd_pct": 85.0,
            },
            "assets": copied_assets,
            "test_suite": {
                "total_tests": len(tests),
                "unit_tests": sum(1 for t in tests if not t["requires_duckdb"]),
                "sql_invariant_tests": sum(1 for t in tests if t["requires_duckdb"]),
                "test_file": "tests/test_credit_risk.py",
                "tests": tests,
                "note": (
                    f"{len(tests)} automated pytest checks in tests/test_credit_risk.py covering "
                    "breakeven APR accounting identity, PD-to-profit monotonicity, RBP caps/elasticity/adverse selection, "
                    "scorecard KS/AUC/Gini/Brier verification, monotonic WoE binning, and 4 DuckDB SQL mart invariants."
                ),
            },
        },
        "vintage": {
            "source": "notebooks/01_eda_validation.ipynb (mart_vintage DuckDB query output)",
            "by_tier": nb_data["vintage_by_tier"],
        },
        "roll_rates": {
            "cash_loans_attrition": _cash_loans_attrition_roll_matrix(),
            "full_portfolio": {
                "source": "notebooks/01_eda_validation.ipynb (mart_roll_rates full portfolio DuckDB query)",
                "total_transitions": total_transitions,
                "rows": nb_roll_rows,
                "cols": nb_roll_cols,
                "values": nb_roll_values,
            },
        },
        "scorecard": {
            "holdout_borrowers": 55644,
            "scoring_dataset": nb_data["scoring_dataset"],
            "application_linkage": nb_data["application_linkage"],
            "metrics_latest_readme": {
                "source": "README.md Key Findings",
                "brier_score": 0.0707,
                "cal_slope": 1.0314,
                "cal_intercept": 0.0625,
                "d1_pred_pd_pct": 1.51,
                "d1_actual_default_pct": 1.64,
                "d10_pred_pd_pct": 25.80,
                "d10_actual_default_pct": 26.16,
            },
            "metrics_dashboard_capture": {
                "source": "assets/02-credit-scorecard-calibration.png",
                "roc_auc": 0.7380,
                "gini": 0.4760,
                "ks": 0.3503,
                "brier_score": 0.0712,
                "cal_slope": 0.99,
                "cal_intercept": -0.021,
            },
            "feature_pipeline": {
                "numeric_count": len(features["numeric"]),
                "categorical_count": len(features["categorical"]),
                "total_candidates": len(features["numeric"]) + len(features["categorical"]),
                "numeric_features": features["numeric"],
                "categorical_features": features["categorical"],
                "gates": [
                    {"step": "1. Monotonic WoE Binning", "rule": "Train-only quantile cuts reduced until non-missing bins are strictly monotonic"},
                    {"step": "2. Predictive Power Filter", "rule": f"Information Value (IV) >= {cfg['DEFAULT_MIN_IV']:.2f}"},
                    {"step": "3. Collinearity Pruning", "rule": "Iterative Variance Inflation Factor (VIF) <= 5.0"},
                    {"step": "4. Sign-Reversal Audit", "rule": "Drop features whose logistic coefficient flips sign relative to WoE"},
                    {"step": "5. Banking Score Scaling", "rule": "PDO = 20, Base Score = 600 at 50:1 odds"},
                ],
            },
            "deciles": [],
        },
        "unit_economics": {
            "verified_tiers": verified_tiers,
            "policy_presets": policy_presets,
        },
        "sql_warehouse": {
            "script_count": len(sql_scripts),
            "scripts": sql_scripts,
        },
    }
    return snapshot


def build_live_duckdb_snapshot() -> dict[str, Any]:
    """Enrich the snapshot directly from data/processed/credit_risk.duckdb when available."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    import pandas as pd  # noqa: PLC0415
    from src.db import get_connection  # noqa: PLC0415
    from src.scorecard import evaluate_scorecard_metrics  # noqa: PLC0415
    from src.simulator import (  # noqa: PLC0415
        find_optimal_cutoff,
        load_portfolio_economics,
        summarize_deciles,
        simulate_policy,
    )

    snapshot = build_repo_artifact_snapshot()
    snapshot["data_mode"] = "live_duckdb"

    df_test = load_portfolio_economics(split="test")
    sc_metrics = evaluate_scorecard_metrics(
        df_test["target"].to_numpy(),
        df_test["pd_hat"].to_numpy(),
    )
    snapshot["scorecard"]["holdout_borrowers"] = int(len(df_test))
    snapshot["scorecard"]["metrics_dashboard_capture"] = {
        "source": "data/processed/credit_risk.duckdb (live evaluate_scorecard_metrics)",
        "roc_auc": round(float(sc_metrics["roc_auc"]), 4),
        "gini": round(float(sc_metrics["gini"]), 4),
        "ks": round(float(sc_metrics["ks"]), 4),
        "brier_score": round(float(sc_metrics["brier_score"]), 4),
        "cal_slope": round(float(sc_metrics["cal_slope"]), 4),
        "cal_intercept": round(float(sc_metrics["cal_intercept"]), 4),
    }

    with get_connection(read_only=True) as conn:
        cal_q = (SQL_DIR / "07_scorecard_decile_calibration.sql").read_text(encoding="utf-8")
        cal_df = conn.execute(cal_q).df()
        snapshot["scorecard"]["deciles"] = json.loads(cal_df.to_json(orient="records"))

        econ_q = (SQL_DIR / "06_decile_economics_summary.sql").read_text(encoding="utf-8")
        econ_df = conn.execute(econ_q).df()
        snapshot["unit_economics"]["live_deciles_baseline"] = json.loads(econ_df.to_json(orient="records"))

    for preset in snapshot["unit_economics"]["policy_presets"]:
        sim, kpis = simulate_policy(
            df=df_test,
            min_score_cutoff=snapshot["meta"]["config"]["min_score_cutoff"],
            pricing_mode=preset["pricing_mode"],
            base_apr=preset["base_apr_pct"] / 100.0,
            target_margin=preset["target_margin_pct"] / 100.0,
            cost_of_funds=preset["cost_of_funds_pct"] / 100.0,
            opex_rate=preset["opex_pct"] / 100.0,
            max_apr_cap=preset["max_apr_cap_pct"] / 100.0,
            price_elasticity=preset["price_elasticity"],
            adverse_selection_factor=preset["adverse_selection"],
        )
        opt_cutoff, _ = find_optimal_cutoff(
            df=df_test,
            pricing_mode=preset["pricing_mode"],
            base_apr=preset["base_apr_pct"] / 100.0,
            target_margin=preset["target_margin_pct"] / 100.0,
            cost_of_funds=preset["cost_of_funds_pct"] / 100.0,
            opex_rate=preset["opex_pct"] / 100.0,
            max_apr_cap=preset["max_apr_cap_pct"] / 100.0,
            price_elasticity=preset["price_elasticity"],
            adverse_selection_factor=preset["adverse_selection"],
        )
        preset["live_kpis"] = {**kpis, "optimal_cutoff": int(opt_cutoff)}
        preset["live_deciles"] = json.loads(summarize_deciles(sim).to_json(orient="records"))

    return snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Export static GitHub Pages showcase snapshot.")
    parser.add_argument(
        "--from-repo-artifacts",
        action="store_true",
        help="Force export from verified repository artifacts even if DuckDB exists.",
    )
    args = parser.parse_args()

    use_duckdb = DB_PATH.exists() and not args.from_repo_artifacts
    snapshot = build_live_duckdb_snapshot() if use_duckdb else build_repo_artifact_snapshot()

    SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_PATH.write_text(json.dumps(snapshot, indent=2) + "\n", encoding="utf-8")
    size_kb = SNAPSHOT_PATH.stat().st_size / 1024.0
    print(f"Wrote {SNAPSHOT_PATH} ({size_kb:.1f} KB) [mode={snapshot['data_mode']}]")


if __name__ == "__main__":
    main()
