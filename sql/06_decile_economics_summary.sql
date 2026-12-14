SELECT
    decile_num,
    risk_decile,
    COUNT(*) AS borrowers,
    ROUND(AVG(credit_score), 0) AS avg_score,
    ROUND(AVG(pd_hat) * 100, 2) AS avg_pd_pct,
    ROUND(AVG(amt_credit), 0) AS avg_loan,
    ROUND(AVG(expected_loss), 0) AS avg_el,
    ROUND(AVG(breakeven_apr) * 100, 1) AS breakeven_apr_pct,
    ROUND(SUM(expected_net_profit) / 1e6, 2) AS total_exp_profit_m
FROM mart_portfolio_economics
WHERE split = 'test'
GROUP BY decile_num, risk_decile
ORDER BY decile_num;
