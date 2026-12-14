SELECT
    contract_type,
    pricing_tier,
    status_t,
    status_t1,
    transition_count
FROM mart_roll_rates
ORDER BY contract_type, pricing_tier, status_t, status_t1;
