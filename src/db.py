from pathlib import Path
import duckdb

DB_PATH = Path("data/processed/credit_risk.duckdb")
RAW_DIR = Path("data/raw")


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def run_sql_file(sql_path: str | Path) -> None:
    path = Path(sql_path)
    if not path.exists():
        raise FileNotFoundError(f"sql file not found: {path}")

    # catch empty or unsaved sql files early
    query = path.read_text(encoding="utf-8").strip()
    if not query:
        raise ValueError(f"sql file is empty (make sure you saved it): {path}")

    with get_connection() as conn:
        conn.execute(query)
    print(f"Executed {path}")


def load_raw_tables() -> None:
    # only load core tables needed for loan tape and scoring
    tables = {
        "raw_app_train": "application_train.csv",
        "raw_prev_apps": "previous_application.csv",
        "raw_installments": "installments_payments.csv",
        "raw_pos_cash": "POS_CASH_balance.csv",
    }

    with get_connection() as conn:
        for table_name, file_name in tables.items():
            file_path = RAW_DIR / file_name
            if not file_path.exists():
                raise FileNotFoundError(f"missing raw file: {file_path}")

            # create or replace so ingestion can be re-run safely
            conn.execute(
                f"""
                CREATE OR REPLACE TABLE {table_name} AS
                SELECT * FROM read_csv_auto('{file_path.as_posix()}');
                """
            )
            count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
            print(f"Loaded {table_name}: {count:,} rows")


if __name__ == "__main__":
    load_raw_tables()