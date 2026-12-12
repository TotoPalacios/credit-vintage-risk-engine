-- build clean table of disbursed closed-end loans with annualized pricing proxy
CREATE OR REPLACE TABLE stg_loans AS
WITH disbursed_ids AS (
    SELECT DISTINCT SK_ID_PREV
    FROM raw_installments
),
base_loans AS (
    SELECT
        p.SK_ID_PREV AS sk_id_prev,
        p.SK_ID_CURR AS sk_id_curr,
        p.NAME_CONTRACT_TYPE AS contract_type,
        -- anchor origination 30 days before first scheduled due date
        CAST(p.DAYS_FIRST_DUE - 30 AS INTEGER) AS origination_day,
        CAST(p.DAYS_FIRST_DUE AS INTEGER) AS first_due_day,
        -- group into true 91.25-day calendar quarters (-1 is most recent quarter)
        CAST(FLOOR((p.DAYS_FIRST_DUE - 30) / 91.25) AS INTEGER) AS origination_quarter,
        CAST(p.AMT_CREDIT AS DOUBLE) AS amt_credit,
        CAST(p.AMT_ANNUITY AS DOUBLE) AS amt_annuity,
        CAST(p.CNT_PAYMENT AS INTEGER) AS term_months,
        -- approximate annualized interest rate (apr) adjusting for loan term
        ROUND(
            (24.0 * ((p.AMT_ANNUITY * p.CNT_PAYMENT) - p.AMT_CREDIT))
            / NULLIF(p.AMT_CREDIT * (p.CNT_PAYMENT + 1), 0),
            4
        ) AS implied_apr
    FROM raw_prev_apps p
    INNER JOIN disbursed_ids d
        ON p.SK_ID_PREV = d.SK_ID_PREV
    WHERE p.NAME_CONTRACT_STATUS = 'Approved'
      AND p.NAME_CONTRACT_TYPE IN ('Consumer loans', 'Cash loans')
      AND p.DAYS_FIRST_DUE < 0
      AND p.AMT_CREDIT > 0
      AND p.AMT_ANNUITY > 0
      AND p.CNT_PAYMENT > 0
)
SELECT
    *,
    CASE
        WHEN implied_apr <= 0.25 THEN '1_Low_APR_Tier'
        WHEN implied_apr <= 0.50 THEN '2_Mid_APR_Tier'
        ELSE '3_High_APR_Tier'
    END AS pricing_tier
FROM base_loans
WHERE implied_apr >= 0;


-- consolidate partial payments and schedule versions to one row per installment
CREATE OR REPLACE TABLE stg_installments AS
SELECT
    i.SK_ID_PREV AS sk_id_prev,
    CAST(i.NUM_INSTALMENT_NUMBER AS INTEGER) AS instalment_num,
    MAX(CAST(i.NUM_INSTALMENT_VERSION AS INTEGER)) AS latest_version,
    CAST(MIN(i.DAYS_INSTALMENT) AS INTEGER) AS due_day,
    CAST(MAX(i.DAYS_ENTRY_PAYMENT) AS INTEGER) AS last_paid_day,
    -- take scheduled amount from the latest schedule version
    ARG_MAX(i.AMT_INSTALMENT, i.NUM_INSTALMENT_VERSION) AS amt_due,
    SUM(COALESCE(i.AMT_PAYMENT, 0)) AS amt_paid
FROM raw_installments i
INNER JOIN stg_loans l
    ON i.SK_ID_PREV = l.sk_id_prev
GROUP BY i.SK_ID_PREV, i.NUM_INSTALMENT_NUMBER;
