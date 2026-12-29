from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.scorecard import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    evaluate_scorecard_metrics,
)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    # population stability index using expected quantiles as fixed bin edges
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp_arr, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp_arr, bins=edges)
    act_counts, _ = np.histogram(act_arr, bins=edges)

    eps = 1e-6
    exp_pct = np.clip(exp_counts / exp_counts.sum(), eps, 1.0)
    act_pct = np.clip(act_counts / act_counts.sum(), eps, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def psi_status(psi: float) -> str:
    if psi < 0.10:
        return "Stable"
    if psi < 0.25:
        return "Watch"
    return "Drift"


def compute_csi(
    df_expected: pd.DataFrame,
    df_actual: pd.DataFrame,
    features: list[str],
    bins: int = 10,
) -> pd.DataFrame:
    # characteristic stability index across numeric features
    rows = []
    for col in features:
        if col not in df_expected.columns or col not in df_actual.columns:
            continue
        psi = compute_psi(df_expected[col].to_numpy(), df_actual[col].to_numpy(), bins=bins)
        rows.append({"feature": col, "csi": round(psi, 4), "status": psi_status(psi)})
    return pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)


def bootstrap_metric_cis(
    y_true: np.ndarray,
    pd_hat: np.ndarray,
    n_boot: int = 200,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    # percentile 95% confidence intervals for core discrimination and calibration metrics
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_true)
    p_arr = np.asarray(pd_hat, dtype=float)
    n = len(y_arr)

    samples: dict[str, list[float]] = {"roc_auc": [], "gini": [], "ks": [], "brier_score": []}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = y_arr[idx]
        if y_b.min() == y_b.max():
            continue
        m = evaluate_scorecard_metrics(y_b, p_arr[idx])
        for k, vals in samples.items():
            vals.append(m[k])

    return {
        k: (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))
        for k, vals in samples.items()
        if vals
    }


def train_challenger_hgb(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    num_cols: list[str] | None = None,
    cat_cols: list[str] | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, float]]:
    # gradient-boosted challenger using sklearn's native HistGradientBoosting (no extra dependencies)
    n_cols = [c for c in (num_cols or NUMERIC_FEATURES) if c in df_train.columns]
    c_cols = [c for c in (cat_cols or CATEGORICAL_FEATURES) if c in df_train.columns]
    cols = n_cols + c_cols

    X_tr = df_train[cols].copy()
    X_te = df_test[cols].copy()
    for col in c_cols:
        cats = pd.Index(X_tr[col].fillna("Missing").astype(str).unique())
        X_tr[col] = pd.Categorical(X_tr[col].fillna("Missing").astype(str), categories=cats)
        X_te[col] = pd.Categorical(X_te[col].fillna("Missing").astype(str), categories=cats)

    model = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.05,
        max_iter=200,
        min_samples_leaf=50,
        categorical_features="from_dtype",
        random_state=seed,
    )
    model.fit(X_tr, df_train["target"])
    test_pd = model.predict_proba(X_te)[:, 1]
    metrics = evaluate_scorecard_metrics(df_test["target"].to_numpy(), test_pd)
    return test_pd, metrics


def compute_swap_set(
    df: pd.DataFrame,
    champ_pd_col: str,
    challenger_pd_col: str,
    approval_rate: float = 0.80,
    profit_col: str = "expected_net_profit",
) -> pd.DataFrame:
    # 2x2 swap-set comparing champion vs challenger at the exact same approval rate
    if not 0.0 < approval_rate < 1.0:
        raise ValueError("approval_rate must be strictly between 0 and 1")

    n = len(df)
    k = max(1, min(n - 1, round(n * approval_rate)))

    # rank lowest pd first (deterministic tie-break via mergesort) so both models approve exactly k borrowers
    champ_approved = np.zeros(n, dtype=bool)
    chal_approved = np.zeros(n, dtype=bool)
    champ_approved[np.argsort(df[champ_pd_col].to_numpy(), kind="mergesort")[:k]] = True
    chal_approved[np.argsort(df[challenger_pd_col].to_numpy(), kind="mergesort")[:k]] = True

    cells = [
        ("Keep-Keep", champ_approved & chal_approved),
        ("Swap-In", (~champ_approved) & chal_approved),
        ("Swap-Out", champ_approved & (~chal_approved)),
        ("Reject-Reject", (~champ_approved) & (~chal_approved)),
    ]

    rows = []
    has_profit = profit_col in df.columns
    for label, mask in cells:
        sub = df.loc[mask]
        cnt = len(sub)
        rows.append(
            {
                "segment": label,
                "borrowers": cnt,
                "share_pct": round(100.0 * cnt / n, 2) if n > 0 else 0.0,
                "realized_default_rate_pct": round(100.0 * float(sub["target"].mean()), 2) if cnt > 0 else 0.0,
                "expected_net_profit": round(float(sub[profit_col].sum()), 2) if (has_profit and cnt > 0) else 0.0,
            }
        )
    return pd.DataFrame(rows)
