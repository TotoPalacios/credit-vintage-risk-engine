import argparse
from pathlib import Path
import sys
import time

# Anchor project root so relative paths work from any working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.db as db
from src.risk_metrics import build_portfolio_economics
from src.scorecard import run_scorecard_pipeline
from src.simulator import load_portfolio_economics, simulate_policy

# Ensure db module paths resolve against project root regardless of CWD
db.DB_PATH = PROJECT_ROOT / "data/processed/credit_risk.duckdb"
db.RAW_DIR = PROJECT_ROOT / "data/raw"

RAW_TABLES = [
    "raw_app_train",
    "raw_prev_apps",
    "raw_installments",
    "raw_pos_cash",
]

SQL_PIPELINE_FILES = [
    PROJECT_ROOT / "sql/01_staging.sql",
    PROJECT_ROOT / "sql/02_loan_tape.sql",
    PROJECT_ROOT / "sql/03_risk_marts.sql",
    PROJECT_ROOT / "sql/04_scoring_features.sql",
]

DASHBOARD_REQUIRED_TABLES = [
    "mart_vintage",
    "mart_roll_rates",
    "mart_scored_borrowers",
    "mart_scorecard_features",
    "mart_portfolio_economics",
]


def get_existing_table_counts() -> dict[str, int]:
    if not db.DB_PATH.exists():
        return {}

    with db.get_connection(read_only=True) as conn:
        existing = {
            row[0]
            for row in conn.execute("SELECT table_name FROM duckdb_tables();").fetchall()
        }
        counts = {}
        for table in existing:
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0])
        return counts


def stage_ingest_raw(rebuild: bool = False) -> None:
    print("\n[Stage 1/5] Raw CSV Ingestion")
    existing_counts = get_existing_table_counts()
    all_raw_ready = all(existing_counts.get(t, 0) > 0 for t in RAW_TABLES)

    if all_raw_ready and not rebuild:
        print("Raw tables already loaded in DuckDB (pass --rebuild to reload from CSV):")
        for table in RAW_TABLES:
            print(f"  - {table}: {existing_counts[table]:,} rows")
        return

    if rebuild:
        print("Full rebuild requested: reloading raw CSV files from data/raw/...")
    else:
        print("Missing raw tables detected: loading raw CSV files from data/raw/...")

    db.load_raw_tables()


def stage_run_sql_marts() -> None:
    print("\n[Stage 2/5] SQL Staging, Loan Tape & Risk Marts")
    for sql_file in SQL_PIPELINE_FILES:
        db.run_sql_file(sql_file)

    counts = get_existing_table_counts()
    sql_outputs = [
        "stg_loans",
        "stg_installments",
        "mart_loan_tape",
        "mart_vintage",
        "mart_roll_rates",
        "mart_scoring_dataset",
    ]
    print("SQL mart row counts:")
    for table in sql_outputs:
        row_cnt = counts.get(table, 0)
        if row_cnt <= 0:
            raise RuntimeError(f"Expected SQL output table '{table}' is missing or empty.")
        print(f"  - {table}: {row_cnt:,} rows")


def stage_train_scorecard() -> None:
    print("\n[Stage 3/5] WoE Credit Scorecard & Out-of-Sample Scoring")
    run_scorecard_pipeline()


def stage_compute_economics() -> None:
    print("\n[Stage 4/5] Empirical EAD/LGD & Portfolio Unit Economics")
    build_portfolio_economics()


def stage_verify_dashboard_readiness() -> None:
    print("\n[Stage 5/5] Dashboard Readiness & Smoke Check")
    counts = get_existing_table_counts()
    for table in DASHBOARD_REQUIRED_TABLES:
        row_cnt = counts.get(table, 0)
        if row_cnt <= 0:
            raise RuntimeError(f"Dashboard dependency '{table}' is missing or empty in {db.DB_PATH}.")
        print(f"  - {table}: {row_cnt:,} rows")

    df_test = load_portfolio_economics(split="test")
    _, kpis = simulate_policy(df_test, min_score_cutoff=560)
    print(
        f"Smoke check passed -> Test split: {kpis['total_borrowers']:,} borrowers | "
        f"Baseline approval (560 cutoff): {kpis['approval_rate_pct']:.1f}% | "
        f"Expected Net Profit: ${kpis['expected_net_profit_m']:,.2f}M"
    )


def run_full_pipeline(rebuild: bool = False) -> None:
    t0 = time.perf_counter()
    print(f"Starting Credit Vintage Risk Engine Pipeline | Warehouse: {db.DB_PATH}")

    try:
        stage_ingest_raw(rebuild=rebuild)
        stage_run_sql_marts()
        stage_train_scorecard()
        stage_compute_economics()
        stage_verify_dashboard_readiness()
    except Exception as exc:
        print(f"\nPIPELINE FAILED: {exc}", file=sys.stderr)
        sys.exit(1)

    elapsed = time.perf_counter() - t0
    print(f"\nPipeline completed successfully in {elapsed:.1f}s. Launch dashboard with: streamlit run app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run end-to-end credit risk data, modeling, and economics pipeline.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force reload of raw CSV files from data/raw/ before rebuilding SQL marts and models.",
    )
    args = parser.parse_args()
    run_full_pipeline(rebuild=args.rebuild)