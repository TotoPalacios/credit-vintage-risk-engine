SELECT
    origination_quarter,
    contract_type,
    pricing_tier,
    mob,
    originated_loans,
    originated_principal,
    ever_30dpd_loans,
    defaulted_loans,
    defaulted_ead,
    ultimate_net_loss
FROM mart_vintage
ORDER BY origination_quarter, contract_type, pricing_tier, mob;
