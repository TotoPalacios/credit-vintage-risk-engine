import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_MIN_IV, SCORECARD_ARTIFACT_PATH
from src.db import get_connection

SQL_DIR = Path(__file__).resolve().parent.parent / "sql"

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


def _compute_woe_table(binned: pd.Series, y: pd.Series) -> pd.DataFrame:
    total_bad = (y == 1).sum()
    total_good = (y == 0).sum()

    stats = pd.DataFrame({"bin": binned, "target": y}).groupby("bin", observed=False)["target"].agg(
        total="count",
        bad="sum",
    )
    stats["good"] = stats["total"] - stats["bad"]

    # apply 0.5 smoothing so empty bins never cause division by zero
    dist_bad = (stats["bad"] + 0.5) / (total_bad + 0.5 * len(stats))
    dist_good = (stats["good"] + 0.5) / (total_good + 0.5 * len(stats))

    stats["woe"] = np.log(dist_good / dist_bad)
    stats["iv_contrib"] = (dist_good - dist_bad) * stats["woe"]
    return stats


def _is_monotonic(values: np.ndarray) -> bool:
    if len(values) <= 2:
        return True
    diffs = np.diff(values)
    return bool(np.all(diffs >= 0) or np.all(diffs <= 0))


def fit_woe_binning(
    df_train: pd.DataFrame,
    y_train: pd.Series,
    num_cols: list[str],
    cat_cols: list[str],
    min_iv: float = DEFAULT_MIN_IV,
    max_bins: int = 10,
) -> tuple[dict, pd.DataFrame]:
    # fit monotonic quantile or discrete bins on train only to avoid leakage
    spec = {}
    iv_rows = []

    for col in num_cols + cat_cols:
        series = df_train[col]
        is_monotonic = True

        if col in num_cols and series.dropna().nunique() > 5:
            non_null = series.dropna()
            best_edges = None
            best_stats = None

            # reduce bin count until non-missing numeric bins have monotonic woe
            for q in range(max_bins, 1, -1):
                _, edges = pd.qcut(non_null, q=q, retbins=True, duplicates="drop")
                if len(edges) < 3:
                    continue
                edges[0] = -np.inf
                edges[-1] = np.inf
                cut_series = pd.cut(series, bins=edges)
                ordered_labels = [str(cat) for cat in cut_series.cat.categories]
                binned = (
                    cut_series.cat.rename_categories(ordered_labels)
                    .cat.add_categories("Missing")
                    .fillna("Missing")
                )
                stats = _compute_woe_table(binned, y_train)

                numeric_woes = np.array([stats.loc[lbl, "woe"] for lbl in ordered_labels if lbl in stats.index])
                if _is_monotonic(numeric_woes):
                    best_edges = edges
                    best_stats = stats
                    break

            if best_edges is not None:
                edges = best_edges
                stats = best_stats
                bin_type = "numeric_cut"
            else:
                edges = None
                binned = series.fillna("Missing").astype(str)
                stats = _compute_woe_table(binned, y_train)
                bin_type = "discrete"
                is_monotonic = False
        else:
            edges = None
            binned = series.fillna("Missing").astype(str)
            stats = _compute_woe_table(binned, y_train)
            bin_type = "discrete"

        iv_value = float(stats["iv_contrib"].sum())
        is_selected = bool(iv_value >= min_iv)

        iv_rows.append(
            {
                "feature": col,
                "iv": round(iv_value, 4),
                "bins": len(stats),
                "monotonic": is_monotonic,
                "selected": is_selected,
                "min_iv": float(min_iv),
            }
        )

        if is_selected:
            spec[col] = {
                "bin_type": bin_type,
                "edges": edges,
                "woe_map": stats["woe"].to_dict(),
                "bin_stats": stats[["total", "bad", "woe"]].reset_index(),
            }

    iv_summary = pd.DataFrame(iv_rows).sort_values("iv", ascending=False).reset_index(drop=True)
    return spec, iv_summary


def transform_woe(df: pd.DataFrame, spec: dict, features: list[str] | None = None) -> pd.DataFrame:
    # map raw features to train-fitted woe values
    cols = features if features is not None else list(spec.keys())
    woe_df = pd.DataFrame(index=df.index)

    for col in cols:
        cfg = spec[col]
        series = df[col]
        if cfg["bin_type"] == "numeric_cut":
            binned = pd.cut(series, bins=cfg["edges"]).astype(str).replace("nan", "Missing")
        else:
            binned = series.fillna("Missing").astype(str)

        woe_df[f"{col}_woe"] = binned.map(cfg["woe_map"]).fillna(0.0)

    return woe_df


def filter_multicollinear_features(X_woe: pd.DataFrame, max_vif: float = 5.0) -> tuple[list[str], dict[str, float]]:
    # compute vif via diagonal of inverse correlation matrix (instant on 200k+ rows)
    cols = list(X_woe.columns)

    while len(cols) > 1:
        corr = np.corrcoef(X_woe[cols].to_numpy(dtype=float), rowvar=False)
        inv_corr = np.linalg.pinv(corr)
        vifs = {col: float(inv_corr[i, i]) for i, col in enumerate(cols)}

        worst_col = max(vifs, key=vifs.get)
        if vifs[worst_col] <= max_vif:
            return cols, vifs
        cols.remove(worst_col)

    return cols, {c: 1.0 for c in cols}


def compute_ks(y_true: np.ndarray, pd_hat: np.ndarray) -> float:
    # kolmogorov-smirnov statistic measuring max separation between good and bad cdfs
    df_ks = pd.DataFrame({"y": y_true, "pd": pd_hat}).sort_values("pd", ascending=False)
    total_bad = (df_ks["y"] == 1).sum()
    total_good = (df_ks["y"] == 0).sum()
    cum_bad = (df_ks["y"] == 1).cumsum() / total_bad
    cum_good = (df_ks["y"] == 0).cumsum() / total_good
    return float(np.max(np.abs(cum_bad - cum_good)))


def evaluate_scorecard_metrics(y_true: np.ndarray, pd_hat: np.ndarray) -> dict[str, float]:
    # compute discrimination and formal calibration metrics
    clipped_pd = np.clip(pd_hat, 1e-6, 1.0 - 1e-6)
    auc = float(roc_auc_score(y_true, clipped_pd))
    gini = 2.0 * auc - 1.0
    ks = compute_ks(y_true, clipped_pd)
    brier = float(brier_score_loss(y_true, clipped_pd))

    # calibration intercept & slope via logistic regression on predicted log-odds
    logit_pd = np.log(clipped_pd / (1.0 - clipped_pd)).reshape(-1, 1)
    cal_model = LogisticRegression(alpha=1e-6, max_iter=1000)
    cal_model.fit(logit_pd, y_true)
    cal_intercept = float(cal_model.intercept_[0])
    cal_slope = float(cal_model.coef_[0][0])

    return {
        "roc_auc": auc,
        "gini": gini,
        "ks": ks,
        "brier_score": brier,
        "cal_intercept": cal_intercept,
        "cal_slope": cal_slope,
    }


def pd_to_score(pd_hat: np.ndarray, base_score: float = 600.0, pdo: float = 20.0, base_odds: float = 20.0) -> np.ndarray:
    # standard banking scorecard scaling (higher score = lower default risk)
    clipped_pd = np.clip(pd_hat, 1e-6, 1 - 1e-6)
    log_odds_bad = np.log(clipped_pd / (1.0 - clipped_pd))
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    return np.round(offset - factor * log_odds_bad, 0).astype(int)


def build_scorecard_points_table(
    spec: dict,
    selected_features: list[str],
    intercept: float,
    coefs: np.ndarray,
    base_score: float = 600.0,
    pdo: float = 20.0,
    base_odds: float = 20.0,
) -> pd.DataFrame:
    # build additive bin-level points table matching pd_to_score scaling
    factor = pdo / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    base_points = round(offset - factor * intercept, 2)

    rows = [
        {
            "feature": "BASE_SCORE",
            "bin": "Intercept",
            "total": None,
            "bad": None,
            "woe": 0.0,
            "coefficient": round(float(intercept), 4),
            "points": base_points,
        }
    ]
    for feat, coef in zip(selected_features, coefs):
        bin_df = spec[feat]["bin_stats"]
        for _, r in bin_df.iterrows():
            rows.append(
                {
                    "feature": feat,
                    "bin": str(r["bin"]),
                    "total": int(r["total"]),
                    "bad": int(r["bad"]),
                    "woe": round(float(r["woe"]), 4),
                    "coefficient": round(float(coef), 4),
                    "points": round(float(-factor * coef * r["woe"]), 2),
                }
            )
    return pd.DataFrame(rows)


def fit_sign_constrained_logistic(
    X_train_woe: pd.DataFrame,
    y_train: pd.Series,
    features: list[str],
) -> tuple[LogisticRegression, list[str]]:
    # drop one positive-coef feature per step because removing a collinear feature often restores the others
    selected = list(features)
    while selected:
        cols = [f"{f}_woe" for f in selected]
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train_woe[cols], y_train)

        positive = [(f, float(c)) for f, c in zip(selected, model.coef_[0]) if c >= 0]
        if not positive:
            return model, selected
        worst_feat = max(positive, key=lambda item: item[1])[0]
        print(f"Dropping sign-reversed feature (coef >= 0): {worst_feat}")
        selected.remove(worst_feat)

    raise ValueError("All features were dropped during sign-reversal pruning.")


def save_scorecard_artifact(
    path: Path,
    spec: dict,
    selected_features: list[str],
    intercept: float,
    coefs: np.ndarray,
    base_score: float = 600.0,
    pdo: float = 20.0,
    base_odds: float = 20.0,
) -> Path:
    # serialize binning rules and linear weights as plain json (no pickle code-execution risk)
    features_payload = {}
    for feat, coef in zip(selected_features, coefs):
        cfg = spec[feat]
        edges = None
        if cfg["edges"] is not None:
            edges = [None if not np.isfinite(e) else float(e) for e in cfg["edges"]]
        features_payload[feat] = {
            "bin_type": cfg["bin_type"],
            "edges": edges,
            "woe_map": {str(k): float(v) for k, v in cfg["woe_map"].items()},
            "coef": float(coef),
        }

    artifact = {
        "schema_version": 1,
        "selected_features": list(selected_features),
        "intercept": float(intercept),
        "base_score": float(base_score),
        "pdo": float(pdo),
        "base_odds": float(base_odds),
        "features": features_payload,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return path


def load_scorecard_artifact(path: Path) -> dict:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    for cfg in artifact["features"].values():
        if cfg["edges"] is not None:
            restored = []
            for idx, edge in enumerate(cfg["edges"]):
                if edge is None:
                    restored.append(-np.inf if idx == 0 else np.inf)
                else:
                    restored.append(float(edge))
            cfg["edges"] = np.array(restored, dtype=float)
    return artifact


def score_applicant(applicant: dict, artifact: dict, top_n_reasons: int = 3) -> dict:
    # score one applicant from a json artifact and rank adverse-action reason codes by points lost vs best bin
    factor = float(artifact["pdo"]) / np.log(2.0)
    logit = float(artifact["intercept"])
    contributions = []

    for feat in artifact["selected_features"]:
        cfg = artifact["features"][feat]
        raw_val = applicant.get(feat)
        is_missing = raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val))

        if is_missing:
            bin_label = "Missing"
        elif cfg["bin_type"] == "numeric_cut":
            bin_label = str(pd.cut(pd.Series([float(raw_val)]), bins=cfg["edges"]).iloc[0])
            if bin_label == "nan":
                bin_label = "Missing"
        else:
            bin_label = str(raw_val)

        woe = float(cfg["woe_map"].get(bin_label, 0.0))
        coef = float(cfg["coef"])
        logit += coef * woe

        pts = -factor * coef * woe
        best_pts = max(-factor * coef * float(w) for w in cfg["woe_map"].values())
        contributions.append(
            {
                "feature": feat,
                "bin": bin_label,
                "points": round(float(pts), 2),
                "points_lost_vs_best": round(float(max(0.0, best_pts - pts)), 2),
            }
        )

    pd_hat = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
    credit_score = int(
        pd_to_score(
            np.array([pd_hat]),
            base_score=float(artifact["base_score"]),
            pdo=float(artifact["pdo"]),
            base_odds=float(artifact["base_odds"]),
        )[0]
    )
    reasons = sorted(contributions, key=lambda r: r["points_lost_vs_best"], reverse=True)[:top_n_reasons]
    return {
        "pd_hat": round(pd_hat, 6),
        "credit_score": credit_score,
        "reason_codes": reasons,
    }


def run_scorecard_pipeline(artifact_path: Path | None = None) -> None:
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
        min_iv=DEFAULT_MIN_IV,
    )

    X_train_woe_all = transform_woe(df_train, spec)
    kept_woe_cols, vif_map = filter_multicollinear_features(X_train_woe_all, max_vif=5.0)
    selected_features = [c.removesuffix("_woe") for c in kept_woe_cols]

    model, selected_features = fit_sign_constrained_logistic(
        X_train_woe=X_train_woe_all,
        y_train=df_train["target"],
        features=selected_features,
    )
    X_train_woe = transform_woe(df_train, spec, features=selected_features)

    X_test_woe = transform_woe(df_test, spec, features=selected_features)
    X_all_woe = transform_woe(df, spec, features=selected_features)

    coef_map = dict(zip(selected_features, model.coef_[0]))
    vif_clean_map = {k.removesuffix("_woe"): round(v, 2) for k, v in vif_map.items()}
    iv_summary["selected"] = iv_summary["feature"].isin(selected_features)
    iv_summary["vif"] = iv_summary["feature"].map(vif_clean_map)
    iv_summary["coefficient"] = iv_summary["feature"].map(coef_map).round(4)

    points_table = build_scorecard_points_table(
        spec=spec,
        selected_features=selected_features,
        intercept=float(model.intercept_[0]),
        coefs=model.coef_[0],
    )

    print("=== top features by information value (iv) ===")
    print(iv_summary.to_string(index=False))

    train_pd = model.predict_proba(X_train_woe)[:, 1]
    test_pd = model.predict_proba(X_test_woe)[:, 1]

    train_metrics = evaluate_scorecard_metrics(df_train["target"].to_numpy(), train_pd)
    test_metrics = evaluate_scorecard_metrics(df_test["target"].to_numpy(), test_pd)

    print("\n=== out-of-sample scorecard performance & calibration (test set) ===")
    print(f"Final selected features: {len(selected_features)}")
    print(f"Train ROC-AUC:       {train_metrics['roc_auc']:.4f}")
    print(f"Test  ROC-AUC:       {test_metrics['roc_auc']:.4f}")
    print(f"Test  Gini:          {test_metrics['gini']:.4f}")
    print(f"Test  KS:            {test_metrics['ks']:.4f}")
    print(f"Test  Brier Score:   {test_metrics['brier_score']:.4f}")
    print(f"Test  Cal Intercept: {test_metrics['cal_intercept']:.4f} (ideal: 0.00)")
    print(f"Test  Cal Slope:     {test_metrics['cal_slope']:.4f} (ideal: 1.00)")

    # fit risk decile cutoffs on train only and apply consistently to full dataset
    _, decile_edges = pd.qcut(train_pd, q=10, retbins=True, duplicates="drop")
    decile_edges[0] = -np.inf
    decile_edges[-1] = np.inf
    decile_labels = [f"D{i}" for i in range(1, len(decile_edges))]

    df["pd_hat"] = np.round(model.predict_proba(X_all_woe)[:, 1], 6)
    df["credit_score"] = pd_to_score(df["pd_hat"].to_numpy())
    df["risk_decile"] = pd.cut(df["pd_hat"], bins=decile_edges, labels=decile_labels).astype(str)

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

    saved_path = save_scorecard_artifact(
        path=artifact_path or SCORECARD_ARTIFACT_PATH,
        spec=spec,
        selected_features=selected_features,
        intercept=float(model.intercept_[0]),
        coefs=model.coef_[0],
    )
    print(f"Saved JSON scorecard artifact to {saved_path}")

    with get_connection() as conn:
        conn.register("scored_df_view", scored_df)
        conn.execute("CREATE OR REPLACE TABLE mart_scored_borrowers AS SELECT * FROM scored_df_view;")

        conn.register("iv_summary_view", iv_summary)
        conn.execute("CREATE OR REPLACE TABLE mart_scorecard_features AS SELECT * FROM iv_summary_view;")

        conn.register("points_table_view", points_table)
        conn.execute("CREATE OR REPLACE TABLE mart_scorecard_points AS SELECT * FROM points_table_view;")

        q_deciles = (SQL_DIR / "07_scorecard_decile_calibration.sql").read_text(encoding="utf-8")
        print("\n=== test set calibration by risk decile (train-fitted cutoffs) ===")
        print(conn.execute(q_deciles).df().to_string(index=False))


if __name__ == "__main__":
    run_scorecard_pipeline()
