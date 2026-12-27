"""Validate docs/data/showcase_snapshot.json schema and basic invariants."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_PATH = REPO_ROOT / "docs" / "data" / "showcase_snapshot.json"

REQUIRED_TOP_KEYS = [
    "schema_version",
    "data_mode",
    "meta",
    "vintage",
    "roll_rates",
    "scorecard",
    "unit_economics",
    "sql_warehouse",
]


def main() -> int:
    if not SNAPSHOT_PATH.exists():
        print(f"FAIL: Missing snapshot file at {SNAPSHOT_PATH}")
        return 1

    data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))

    missing = [k for k in REQUIRED_TOP_KEYS if k not in data]
    if missing:
        print(f"FAIL: Missing top-level keys: {missing}")
        return 1

    vintage_rows = data["vintage"].get("by_tier", [])
    if len(vintage_rows) < 12:
        print(f"FAIL: Expected >= 12 vintage rows, found {len(vintage_rows)}")
        return 1

    for matrix_key in ("cash_loans_attrition", "full_portfolio"):
        mat = data["roll_rates"].get(matrix_key, {})
        rows = mat.get("rows", [])
        vals = mat.get("values", [])
        if len(rows) != 5 or len(vals) != 5:
            print(f"FAIL: Roll-rate matrix '{matrix_key}' must have 5 rows")
            return 1
        for idx, row_vals in enumerate(vals):
            row_sum = sum(float(v) for v in row_vals)
            if abs(row_sum - 100.0) > 0.3:
                print(f"FAIL: Roll-rate matrix '{matrix_key}' row {idx} sums to {row_sum:.2f}%")
                return 1

    presets = data["unit_economics"].get("policy_presets", [])
    if len(presets) < 3:
        print(f"FAIL: Expected >= 3 policy presets, found {len(presets)}")
        return 1

    sql_scripts = data["sql_warehouse"].get("scripts", [])
    if len(sql_scripts) != 10:
        print(f"FAIL: Expected 10 SQL scripts, found {len(sql_scripts)}")
        return 1

    tests = data["meta"]["test_suite"].get("tests", [])
    if len(tests) != 6:
        print(f"FAIL: Expected 6 pytest functions, found {len(tests)}")
        return 1

    size_kb = SNAPSHOT_PATH.stat().st_size / 1024.0
    print(
        f"PASS: {SNAPSHOT_PATH.name} ({size_kb:.1f} KB, mode={data['data_mode']}) - "
        f"{len(vintage_rows)} vintage rows, {len(presets)} policy presets, "
        f"{len(sql_scripts)} SQL scripts, {len(tests)} pytest checks."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
