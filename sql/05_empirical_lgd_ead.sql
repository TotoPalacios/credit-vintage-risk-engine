WITH defaulted_cash_loans AS (
    SELECT
        sk_id_prev,
        MAX(amt_credit) AS amt_credit,
        MAX(ead_at_default) AS ead_amount,
        MAX(recovered_after_default) AS recovered_amount
    FROM mart_loan_tape
    WHERE contract_type = 'Cash loans'
      AND first_default_mob IS NOT NULL
    GROUP BY sk_id_prev
)
SELECT
    COUNT(*) AS defaulted_loans,
    ROUND(SUM(ead_amount) / NULLIF(SUM(amt_credit), 0), 4) AS empirical_ead_factor,
    ROUND(
        1.0 - LEAST(1.0, SUM(recovered_amount) / NULLIF(SUM(ead_amount), 0)),
        4
    ) AS empirical_lgd
FROM defaulted_cash_loans
WHERE ead_amount > 0;
