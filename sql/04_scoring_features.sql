-- build borrower-level feature dataset combining application data and prior loan tape history
CREATE OR REPLACE TABLE mart_scoring_dataset AS
WITH prior_loan_summary AS (
    SELECT
        sk_id_curr,
        COUNT(*) AS prior_loans_count,
        ROUND(AVG(amt_credit), 2) AS prior_avg_credit,
        ROUND(AVG(implied_apr), 4) AS prior_avg_apr,
        ROUND(MAX(implied_apr), 4) AS prior_max_apr
    FROM stg_loans
    GROUP BY sk_id_curr
),
prior_tape_behavior AS (
    SELECT
        sk_id_curr,
        MAX(sk_dpd) AS prior_max_dpd,
        MAX(is_ever_30dpd) AS prior_ever_30dpd,
        MAX(is_ever_90dpd) AS prior_ever_90dpd,
        COUNT(DISTINCT sk_id_prev) FILTER (WHERE dpd_bucket = '5_Paid_Off') AS prior_paid_off_loans
    FROM mart_loan_tape
    GROUP BY sk_id_curr
)
SELECT
    a.SK_ID_CURR AS sk_id_curr,
    CAST(a.TARGET AS INTEGER) AS target,
    CAST(a.AMT_INCOME_TOTAL AS DOUBLE) AS amt_income_total,
    CAST(a.AMT_CREDIT AS DOUBLE) AS amt_credit,
    CAST(a.AMT_ANNUITY AS DOUBLE) AS amt_annuity,
    CAST(a.AMT_GOODS_PRICE AS DOUBLE) AS amt_goods_price,
    -- core underwriting debt-to-income and collateral ratios
    ROUND(a.AMT_CREDIT / NULLIF(a.AMT_INCOME_TOTAL, 0), 4) AS credit_to_income,
    ROUND(a.AMT_ANNUITY / NULLIF(a.AMT_INCOME_TOTAL, 0), 4) AS annuity_to_income,
    ROUND(a.AMT_CREDIT / NULLIF(a.AMT_GOODS_PRICE, 0), 4) AS credit_to_goods_ratio,
    ROUND(ABS(a.DAYS_BIRTH) / 365.25, 1) AS age_years,
    -- home credit encodes unemployed or pensioners as 365243
    CASE
        WHEN a.DAYS_EMPLOYED = 365243 OR a.DAYS_EMPLOYED > 0 THEN NULL
        ELSE ROUND(ABS(a.DAYS_EMPLOYED) / 365.25, 2)
    END AS years_employed,
    a.EXT_SOURCE_1 AS ext_source_1,
    a.EXT_SOURCE_2 AS ext_source_2,
    a.EXT_SOURCE_3 AS ext_source_3,
    a.NAME_EDUCATION_TYPE AS education_type,
    a.NAME_INCOME_TYPE AS income_type,
    -- behavioral features from prior loans
    COALESCE(s.prior_loans_count, 0) AS prior_loans_count,
    s.prior_avg_credit,
    s.prior_avg_apr,
    s.prior_max_apr,
    COALESCE(b.prior_max_dpd, 0) AS prior_max_dpd,
    COALESCE(b.prior_ever_30dpd, 0) AS prior_ever_30dpd,
    COALESCE(b.prior_ever_90dpd, 0) AS prior_ever_90dpd,
    ROUND(
        COALESCE(b.prior_paid_off_loans, 0) * 1.0 / NULLIF(s.prior_loans_count, 0),
        4
    ) AS prior_paid_off_ratio
FROM raw_app_train a
LEFT JOIN prior_loan_summary s
    ON a.SK_ID_CURR = s.sk_id_curr
LEFT JOIN prior_tape_behavior b
    ON a.SK_ID_CURR = b.sk_id_curr
WHERE a.NAME_CONTRACT_TYPE = 'Cash loans'
  AND a.AMT_CREDIT > 0
  AND a.AMT_ANNUITY > 0;