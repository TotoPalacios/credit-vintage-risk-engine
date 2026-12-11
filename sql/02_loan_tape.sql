-- build monthly loan tape with point-in-time dpd buckets, absorbing default flags, and true ead
CREATE OR REPLACE TABLE mart_loan_tape AS
WITH pos_dedup AS (
    -- deduplicate to one row per loan and calendar month
    SELECT
        p.SK_ID_PREV AS sk_id_prev,
        CAST(p.MONTHS_BALANCE AS INTEGER) AS months_balance,
        MAX(COALESCE(p.SK_DPD, 0)) AS sk_dpd,
        MAX(COALESCE(p.SK_DPD_DEF, 0)) AS sk_dpd_def,
        MAX(p.CNT_INSTALMENT) AS total_scheduled_inst,
        MIN(p.CNT_INSTALMENT_FUTURE) AS remaining_inst,
        -- prioritize worst status if multiple rows exist in the same month
        ARG_MAX(p.NAME_CONTRACT_STATUS, COALESCE(p.SK_DPD, 0)) AS contract_status
    FROM raw_pos_cash p
    INNER JOIN stg_loans l
        ON p.SK_ID_PREV = l.sk_id_prev
    GROUP BY p.SK_ID_PREV, p.MONTHS_BALANCE
),
paid_totals AS (
    -- sum actual payments collected per loan from staging installments
    SELECT
        sk_id_prev,
        SUM(amt_paid) AS total_amt_paid
    FROM stg_installments
    GROUP BY sk_id_prev
),
mob_indexed AS (
    SELECT
        d.sk_id_prev,
        l.sk_id_curr,
        l.contract_type,
        l.pricing_tier,
        l.origination_quarter,
        l.amt_credit,
        l.amt_annuity,
        l.term_months,
        l.implied_apr,
        d.months_balance,
        -- anchor month on book (mob) to first observed month of the loan
        d.months_balance - MIN(d.months_balance) OVER (PARTITION BY d.sk_id_prev) AS mob,
        d.sk_dpd,
        d.sk_dpd_def,
        d.remaining_inst,
        d.contract_status,
        COALESCE(pt.total_amt_paid, 0.0) AS total_amt_paid,
        -- estimate active remaining principal balance from remaining installment ratio
        CASE
            WHEN d.contract_status IN ('Completed', 'Returned to the store', 'Canceled') THEN 0.0
            WHEN d.total_scheduled_inst > 0 AND d.remaining_inst IS NOT NULL
                THEN ROUND(l.amt_credit * LEAST(1.0, GREATEST(0.0, d.remaining_inst * 1.0 / d.total_scheduled_inst)), 2)
            ELSE l.amt_credit
        END AS est_remaining_principal
    FROM pos_dedup d
    INNER JOIN stg_loans l
        ON d.sk_id_prev = l.sk_id_prev
    LEFT JOIN paid_totals pt
        ON d.sk_id_prev = pt.sk_id_prev
),
bucketed AS (
    SELECT
        *,
        CASE
            WHEN contract_status IN ('Demand', 'Amortized debt') OR sk_dpd > 90 THEN '4_Default_90Plus'
            WHEN contract_status IN ('Completed', 'Returned to the store', 'Canceled') THEN '5_Paid_Off'
            WHEN sk_dpd BETWEEN 61 AND 90 THEN '3_DPD_61_90'
            WHEN sk_dpd BETWEEN 31 AND 60 THEN '2_DPD_31_60'
            WHEN sk_dpd BETWEEN 1 AND 30 THEN '1_DPD_1_30'
            ELSE '0_Current'
        END AS dpd_bucket
    FROM mob_indexed
    -- keep first 36 months on book to cover standard closed-end loan terms
    WHERE mob <= 36
),
default_timing AS (
    SELECT
        *,
        MIN(CASE WHEN dpd_bucket = '4_Default_90Plus' THEN mob ELSE NULL END) OVER (
            PARTITION BY sk_id_prev
        ) AS first_default_mob
    FROM bucketed
)
SELECT
    sk_id_prev,
    sk_id_curr,
    contract_type,
    pricing_tier,
    origination_quarter,
    amt_credit,
    term_months,
    implied_apr,
    months_balance,
    mob,
    sk_dpd,
    remaining_inst,
    contract_status,
    est_remaining_principal,
    dpd_bucket,
    -- absorbing delinquency indicators for vintage analysis
    MAX(CASE WHEN sk_dpd > 30 OR dpd_bucket = '4_Default_90Plus' THEN 1 ELSE 0 END) OVER (
        PARTITION BY sk_id_prev
        ORDER BY mob
        ROWS UNBOUNDED PRECEDING
    ) AS is_ever_30dpd,
    MAX(CASE WHEN dpd_bucket = '4_Default_90Plus' THEN 1 ELSE 0 END) OVER (
        PARTITION BY sk_id_prev
        ORDER BY mob
        ROWS UNBOUNDED PRECEDING
    ) AS is_ever_90dpd,
    first_default_mob,
    -- compute unpaid principal at default by subtracting principal share of collected payments
    CASE
        WHEN first_default_mob IS NOT NULL THEN
            ROUND(
                GREATEST(
                    0.0,
                    amt_credit - (total_amt_paid * (amt_credit / NULLIF(amt_annuity * term_months, 0)))
                ),
                2
            )
        ELSE 0.0
    END AS ead_at_default
FROM default_timing;