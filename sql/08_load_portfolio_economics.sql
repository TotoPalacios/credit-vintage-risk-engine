SELECT
    sk_id_curr,
    split,
    target,
    amt_credit,
    amt_annuity,
    credit_to_income,
    pd_hat,
    credit_score,
    risk_decile,
    decile_num,
    est_term_months,
    ead,
    lgd,
    expected_loss,
    breakeven_apr
FROM mart_portfolio_economics
WHERE split = ?;
