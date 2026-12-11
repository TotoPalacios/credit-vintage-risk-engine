from pathlib import Path
import sys

# ensure project root is importable when running file directly via vs code play button
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.db import get_connection

NUMERIC_FEATURES = [
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "credit_to_income",
    "annuity_to_income",
    "credit_to_goods_ratio",
    "age_years",
    "years_employed",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
    "prior_loans_count",
    "prior_avg_credit",
    "prior_avg_apr",
    "prior_max_apr",
    "prior_max_dpd",
    "prior_ever_30dpd",
    "prior_ever_90dpd",
    "prior_paid_off_ratio",
]

CATEGORICAL_FEATURES = [
    "education_type",
    "income_type",
]


def fit_woe_binning(
    df_train: pd.DataFrame,
    y_train: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    min_iv: float = 0.02,
) -> tuple[dict, pd.DataFrame]:
    # fit quantile or discrete bins on train only to avoid leakage
    spec = {}
    iv_rows = []

    total_bad = (y_train == 1).sum()
    total_good = (y_train == 0).sum()

    for col in num_cols + cat_cols:
        series = df_train[col]

        if col in num_cols and series.dropna().nunique() > 5:
            non_null = series.dropna()
            _, edges = pd.qcut(non_null, q=10, retbins=True, duplicates="drop")
            if len(edges) >= 3:
                edges[0] = -np.inf
                edges[-1] = np.inf
                binned = pd.cut(series, bins=edges).astype(str)
                binned = binned.replace("nan", "Missing")
                bin_type = "numeric_cut"
            else:
                edges = None
                binned = series.fillna("Missing").astype(str)
                bin_type = "discrete"
        else:
            edges = None
            binned = series.fillna("Missing").astype(str)
            bin_type = "discrete"

        stats = pd.DataFrame({"bin": binned, "target": y_train}).groupby("bin", observed=False)["target"].agg(
            total="count",
            bad="sum",
        )
        stats["good"] = stats["total"] - stats["bad"]

        # apply 0.5 smoothing so empty bins never cause division by zero
        dist_bad = (stats["bad"] + 0.5) / (total_bad + 0.5 * len(stats))
        dist_good = (stats["good"] + 0.5) / (total_good + 0.5 * len(stats))

        stats["woe"] = np.log(dist_good / dist_bad)
        stats["iv_contrib"] = (dist_good - dist_bad) * stats["woe"]
        iv_value = float(stats["iv_contrib"].sum())
        is_selected = bool(iv_value >= min_iv)

        iv_rows.append(
            {
                "feature": col,
                "iv": round(iv_value, 4),
                "bins": int(len(stats)),
                "selected": is_selected,
                "min_iv": float(min_iv),
            }
        )

        if is_selected:
            spec[col] = {
                "bin_type": bin_type,
                "edges": edges,
                "woe_map": stats["woe"].to_dict(),
            }

    iv_summary = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    return spec, iv_summary


def transform_woe(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    # map raw features to train-fitted woe values
    woe_df = pd.DataFrame(index=df.index)

    for col, cfg in spec.items():
        series = df[col]
        if cfg["bin_type"] == "numeric_cut":
            binned = pd.cut(series, bins=cfg["edges"]).astype(str).replace("nan", "Missing")
        else:
            binned = series.fillna("Missing").astype(str)

        woe_df[f"{col}_woe"] = binned.map(cfg["woe_map"]).fillna(0.0)

    return woe_df


def compute_ks(y_true: np.ndarray, pd_hat: np.ndarray) -> float:
    # kolmogorov-smirnov statistic measuring max separation between good and bad cdfs
    df_ks = pd.DataFrame({"y": y_true, "pd": pd_hat}).sort_values("pd", ascending=False)
    total_bad = (df_ks["y"] == 1).sum()
    total_good = (df_ks["y"] == 0).sum()
    cum_bad = (df_ks["y"] == 1).cumsum() / total_bad
    cum_good = (df_ks["y"] == 0).cumsum() / total_good
    return float(np.max(np.abs(cum_bad - cum_good)))


def evaluate_scorecard_metrics(y_true: np.ndarray, pd_hat: np.ndarray) -> dict[str, float]:
    # compute discrimination metrics from binary targets and predicted probabilities
    auc = float(roc_auc_score(y_true, pd_hat))
    gini = 2.0 * auc - 1.0
    ks = compute_ks(y_true, pd_hat)
    return {
        "roc_auc": auc,
        "gini": gini,
        "ks": ks,
    }


def pd_to_score(pd_hat: np.ndarray, base_score: float = 600.0, pdo: float = 20.0, base_odds: float = 20.0) -> np.ndarray:
    # standard banking scorecard scaling (higher score = lower default risk)
    clipped_pd = np.clip(pd_hat, 1e-6, 1 - 1e-6)
    log_odds_bad = np.log(clipped_pd / (1.0 - clipped_pd))
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    return np.round(offset - factor * log_odds_bad, 0).astype(int)


def run_scorecard_pipeline() -> None:
    with get_connection(read_only=True) as conn:
        df = conn.execute("SELECT * FROM mart_scoring_dataset").df()

    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.20,
        random_state=42,
        stratify=df["target"],
    )

    df["split"] = "train"
    df.loc[test_idx, "split"] = "test"

    df_train = df.loc[train_idx]
    df_test = df.loc[test_idx]

    spec, iv_summary = fit_woe_binning(
        df_train=df_train,
        y_train=df_train["target"],
        num_cols=NUMERIC_FEATURES,
        cat_cols=CATEGORICAL_FEATURES,
        min_iv=0.02,
    )

    X_train_woe = transform_woe(df_train, spec)
    X_test_woe = transform_woe(df_test, spec)
    X_all_woe = transform_woe(df, spec)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_woe, df_train["target"])

    coef_map = dict(zip(spec.keys(), model.coef_[0]))
    iv_summary["coefficient"] = iv_summary["feature"].map(coef_map).round(4)

    print("=== top features by information value (iv) ===")
    print(iv_summary.to_string(index=False))

    train_pd = model.predict_proba(X_train_woe)[:, 1]
    test_pd = model.predict_proba(X_test_woe)[:, 1]

    train_metrics = evaluate_scorecard_metrics(df_train["target"].to_numpy(), train_pd)
    test_metrics = evaluate_scorecard_metrics(df_test["target"].to_numpy(), test_pd)

    print("\n=== out-of-sample scorecard performance (test set) ===")
    print(f"Selected features (IV >= 0.02): {int(iv_summary['selected'].sum())}")
    print(f"Train ROC-AUC: {train_metrics['roc_auc']:.4f}")
    print(f"Test  ROC-AUC: {test_metrics['roc_auc']:.4f}")
    print(f"Test  Gini:    {test_metrics['gini']:.4f}")
    print(f"Test  KS:      {test_metrics['ks']:.4f}")

    # score full borrower base and save back to duckdb
    df["pd_hat"] = np.round(model.predict_proba(X_all_woe)[:, 1], 6)
    df["credit_score"] = pd_to_score(df["pd_hat"].to_numpy())
    df["risk_decile"] = pd.qcut(df["pd_hat"], q=10, labels=[f"D{i}" for i in range(1, 11)]).astype(str)

    out_cols = [
        "sk_id_curr",
        "split",
        "target",
        "amt_credit",
        "amt_annuity",
        "credit_to_income",
        "ext_source_2",
        "ext_source_3",
        "prior_loans_count",
        "prior_ever_30dpd",
        "pd_hat",
        "credit_score",
        "risk_decile",
    ]
    scored_df = df[out_cols].copy()

    with get_connection() as conn:
        conn.register("scored_df_view", scored_df)
        conn.execute("CREATE OR REPLACE TABLE mart_scored_borrowers AS SELECT * FROM scored_df_view;")

        conn.register("iv_summary_view", iv_summary)
        conn.execute("CREATE OR REPLACE TABLE mart_scorecard_features AS SELECT * FROM iv_summary_view;")

        q_deciles = """
        SELECT
            risk_decile,
            COUNT(*) AS borrowers,
            MIN(credit_score) AS min_score,
            MAX(credit_score) AS max_score,
            ROUND(AVG(pd_hat) * 100, 2) AS avg_pred_pd_pct,
            ROUND(AVG(target) * 100, 2) AS actual_default_pct
        FROM mart_scored_borrowers
        WHERE split = 'test'
        GROUP BY risk_decile
        ORDER BY risk_decile;
        """
        print("\n=== test set calibration by risk decile (d1 = lowest risk, d10 = highest risk) ===")
        print(conn.execute(q_deciles).df().to_string(index=False))


if __name__ == "__main__":
    run_scorecard_pipeline()