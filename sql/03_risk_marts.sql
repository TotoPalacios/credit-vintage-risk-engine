-- build right-censored vintage curves at cohort x product x pricing_tier x mob grain
CREATE OR REPLACE TABLE mart_vintage AS
WITH loan_lifecycle AS (
    -- collapse monthly tape to one summary row per loan
    SELECT
        sk_id_prev,
        contract_type,
        pricing_tier,
        origination_quarter,
        amt_credit,
        LEAST(36, ABS(MIN(months_balance))) AS max_observable_mob,
        MIN(CASE WHEN is_ever_30dpd = 1 THEN mob ELSE NULL END) AS first_30dpd_mob,
        MIN(first_default_mob) AS first_default_mob,
        MAX(ead_at_default) AS ead_at_default,
        MAX(ultimate_loss_at_default) AS ultimate_loss_at_default
    FROM mart_loan_tape
    GROUP BY
        sk_id_prev,
        contract_type,
        pricing_tier,
        origination_quarter,
        amt_credit
),
grouped_lifecycle AS (
    -- pre-aggregate loans with identical lifecycle timings before expanding across mob
    SELECT
        origination_quarter,
        contract_type,
        pricing_tier,
        max_observable_mob,
        first_30dpd_mob,
        first_default_mob,
        COUNT(*) AS loan_cnt,
        SUM(amt_credit) AS principal_sum,
        SUM(ead_at_default) AS ead_sum,
        SUM(ultimate_loss_at_default) AS net_loss_sum
    FROM loan_lifecycle
    GROUP BY ALL
)
SELECT
    g.origination_quarter,
    g.contract_type,
    g.pricing_tier,
    m.mob,
    SUM(g.loan_cnt) AS originated_loans,
    ROUND(SUM(g.principal_sum), 2) AS originated_principal,
    SUM(CASE WHEN g.first_30dpd_mob IS NOT NULL AND g.first_30dpd_mob <= m.mob THEN g.loan_cnt ELSE 0 END) AS ever_30dpd_loans,
    SUM(CASE WHEN g.first_default_mob IS NOT NULL AND g.first_default_mob <= m.mob THEN g.loan_cnt ELSE 0 END) AS defaulted_loans,
    ROUND(SUM(CASE WHEN g.first_default_mob IS NOT NULL AND g.first_default_mob <= m.mob THEN g.ead_sum ELSE 0.0 END), 2) AS defaulted_ead,
    ROUND(SUM(CASE WHEN g.first_default_mob IS NOT NULL AND g.first_default_mob <= m.mob THEN g.net_loss_sum ELSE 0.0 END), 2) AS ultimate_net_loss,
    ROUND(
        100.0 * SUM(CASE WHEN g.first_30dpd_mob IS NOT NULL AND g.first_30dpd_mob <= m.mob THEN g.loan_cnt ELSE 0 END)
        / SUM(g.loan_cnt),
        3
    ) AS cum_30dpd_rate_pct,
    ROUND(
        100.0 * SUM(CASE WHEN g.first_default_mob IS NOT NULL AND g.first_default_mob <= m.mob THEN g.loan_cnt ELSE 0 END)
        / SUM(g.loan_cnt),
        3
    ) AS cum_default_rate_pct,
    ROUND(
        100.0 * SUM(CASE WHEN g.first_default_mob IS NOT NULL AND g.first_default_mob <= m.mob THEN g.ead_sum ELSE 0.0 END)
        / NULLIF(SUM(g.principal_sum), 0),
        3
    ) AS cum_ead_default_rate_pct,
    ROUND(
        100.0 * SUM(CASE WHEN g.first_default_mob IS NOT NULL AND g.first_default_mob <= m.mob THEN g.net_loss_sum ELSE 0.0 END)
        / NULLIF(SUM(g.principal_sum), 0),
        3
    ) AS cum_net_loss_rate_pct
FROM grouped_lifecycle g
CROSS JOIN generate_series(0, 36) AS m(mob)
WHERE g.max_observable_mob >= m.mob
GROUP BY ALL
HAVING SUM(g.loan_cnt) >= 100
ORDER BY g.origination_quarter, g.contract_type, g.pricing_tier, m.mob;


-- build month-over-month delinquency transition matrix without survivorship bias
CREATE OR REPLACE TABLE mart_roll_rates AS
WITH transition_counts AS (
    SELECT
        t0.contract_type,
        t0.pricing_tier,
        t0.dpd_bucket AS status_t,
        CASE
            WHEN t1.dpd_bucket IS NOT NULL THEN t1.dpd_bucket
            WHEN t0.dpd_bucket = '4_Default_90Plus' THEN '6_Write_Off_Exit'
            WHEN t0.remaining_inst IS NOT NULL AND t0.remaining_inst <= 1 THEN '5_Paid_Off'
            ELSE '7_Attrited_Exit'
        END AS status_t1,
        COUNT(*) AS transition_count
    FROM mart_loan_tape t0
    LEFT JOIN mart_loan_tape t1
        ON t0.sk_id_prev = t1.sk_id_prev
       AND t1.mob = t0.mob + 1
    WHERE t0.dpd_bucket <> '5_Paid_Off'
      -- exclude right-censored boundary rows where t+1 is outside the observation window
      AND t0.months_balance < -1
      AND t0.mob < 36
    GROUP BY ALL
)
SELECT
    contract_type,
    pricing_tier,
    status_t,
    status_t1,
    transition_count,
    ROUND(
        100.0 * transition_count / SUM(transition_count) OVER (PARTITION BY contract_type, pricing_tier, status_t),
        2
    ) AS transition_prob_pct
FROM transition_counts
ORDER BY contract_type, pricing_tier, status_t, status_t1;