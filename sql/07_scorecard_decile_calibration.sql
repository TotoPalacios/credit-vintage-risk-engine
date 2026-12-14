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
ORDER BY CAST(REPLACE(risk_decile, 'D', '') AS INTEGER);
