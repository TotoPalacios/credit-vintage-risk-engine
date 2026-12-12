-- build monthly loan tape with point-in-time dpd buckets, absorbing default flags, and amortizing ead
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
        -- estimate remaining principal via pv of remaining installments (french amortization)
        CASE
            WHEN d.contract_status IN ('Completed', 'Returned to the store', 'Canceled') THEN 0.0
            WHEN d.remaining_inst IS NOT NULL AND d.remaining_inst <= 0 THEN 0.0
            WHEN d.remaining_inst IS NOT NULL AND l.implied_apr > 0 THEN
                ROUND(
                    LEAST(
                        l.amt_credit,
                        GREATEST(
                            0.0,
                            l.amt_annuity * (1.0 - POWER(1.0 + (l.implied_apr / 12.0), -d.remaining_inst))
                            / (l.implied_apr / 12.0)
                        )
                    ),
                    2
                )
            WHEN d.remaining_inst IS NOT NULL THEN
                ROUND(LEAST(l.amt_credit, GREATEST(0.0, l.amt_annuity * d.remaining_inst)), 2)
            ELSE l.amt_credit
        END AS est_remaining_principal
    FROM pos_dedup d
    INNER JOIN stg_loans l
        ON d.sk_id_prev = l.sk_id_prev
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
),
defaulted_loans AS (
    -- capture exact default month and pv remaining principal at default
    SELECT
        sk_id_prev,
        MIN(months_balance) AS default_month_bal,
        ARG_MIN(est_remaining_principal, mob) AS pv_ead_at_default
    FROM default_timing
    WHERE dpd_bucket = '4_Default_90Plus'
    GROUP BY sk_id_prev
),
default_cashflows AS (
    -- split raw payment rows by actual payment date to avoid partial-installment distortion
    SELECT
        d.sk_id_prev,
        d.pv_ead_at_default,
        COALESCE(
            SUM(i.AMT_PAYMENT) FILTER (
                WHERE COALESCE(i.DAYS_ENTRY_PAYMENT, i.DAYS_INSTALMENT) <= d.default_month_bal * 30
            ),
            0.0
        ) AS paid_before_default,
        COALESCE(
            SUM(i.AMT_PAYMENT) FILTER (
                WHERE COALESCE(i.DAYS_ENTRY_PAYMENT, i.DAYS_INSTALMENT) > d.default_month_bal * 30
            ),
            0.0
        ) AS recovered_after_default
    FROM defaulted_loans d
    LEFT JOIN raw_installments i
        ON d.sk_id_prev = i.SK_ID_PREV
    GROUP BY d.sk_id_prev, d.pv_ead_at_default
)
SELECT
    dt.sk_id_prev,
    dt.sk_id_curr,
    dt.contract_type,
    dt.pricing_tier,
    dt.origination_quarter,
    dt.amt_credit,
    dt.term_months,
    dt.implied_apr,
    dt.months_balance,
    dt.mob,
    dt.sk_dpd,
    dt.remaining_inst,
    dt.contract_status,
    dt.est_remaining_principal,
    dt.dpd_bucket,
    -- absorbing delinquency indicators for vintage analysis
    MAX(CASE WHEN dt.sk_dpd > 30 OR dt.dpd_bucket = '4_Default_90Plus' THEN 1 ELSE 0 END) OVER (
        PARTITION BY dt.sk_id_prev
        ORDER BY dt.mob
        ROWS UNBOUNDED PRECEDING
    ) AS is_ever_30dpd,
    MAX(CASE WHEN dt.dpd_bucket = '4_Default_90Plus' THEN 1 ELSE 0 END) OVER (
        PARTITION BY dt.sk_id_prev
        ORDER BY dt.mob
        ROWS UNBOUNDED PRECEDING
    ) AS is_ever_90dpd,
    dt.first_default_mob,
    ROUND(COALESCE(dc.paid_before_default, 0.0), 2) AS paid_before_default,
    ROUND(COALESCE(dc.recovered_after_default, 0.0), 2) AS recovered_after_default,
    -- principal outstanding at default (ead) without post-default recovery leakage
    CASE
        WHEN dt.first_default_mob IS NOT NULL THEN
            ROUND(
                COALESCE(
                    NULLIF(dc.pv_ead_at_default, 0.0),
                    GREATEST(
                        0.0,
                        dt.amt_credit - (
                            COALESCE(dc.paid_before_default, 0.0)
                            * (dt.amt_credit / NULLIF(dt.amt_annuity * dt.term_months, 0))
                        )
                    )
                ),
                2
            )
        ELSE 0.0
    END AS ead_at_default,
    -- ultimate net principal loss after post-default recoveries
    CASE
        WHEN dt.first_default_mob IS NOT NULL THEN
            ROUND(
                GREATEST(
                    0.0,
                    COALESCE(
                        NULLIF(dc.pv_ead_at_default, 0.0),
                        GREATEST(
                            0.0,
                            dt.amt_credit - (
                                COALESCE(dc.paid_before_default, 0.0)
                                * (dt.amt_credit / NULLIF(dt.amt_annuity * dt.term_months, 0))
                            )
                        )
                    ) - COALESCE(dc.recovered_after_default, 0.0)
                ),
                2
            )
        ELSE 0.0
    END AS ultimate_loss_at_default
FROM default_timing dt
LEFT JOIN default_cashflows dc
    ON dt.sk_id_prev = dc.sk_id_prev;