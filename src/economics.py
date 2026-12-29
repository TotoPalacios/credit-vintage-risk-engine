import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_COST_OF_FUNDS,
    DEFAULT_INTEREST_SURVIVAL_SHARE,
    DEFAULT_OPEX_RATE,
)


def compute_unit_economics(
    df: pd.DataFrame,
    offered_apr: float | pd.Series | np.ndarray,
    cost_of_funds: float = DEFAULT_COST_OF_FUNDS,
    opex_rate: float = DEFAULT_OPEX_RATE,
    default_interest_survival_share: float = DEFAULT_INTEREST_SURVIVAL_SHARE,
    pd_col: str = "pd_hat",
) -> pd.DataFrame:
    # single source of truth for interest survival, breakeven apr, and expected net profit
    if not 0.0 <= default_interest_survival_share <= 1.0:
        raise ValueError("default_interest_survival_share must be between 0 and 1")

    out = df.copy()
    term_years = out["est_term_months"] / 12.0
    avg_bal_factor = (out["est_term_months"] + 1.0) / (2.0 * out["est_term_months"])
    interest_survival_factor = 1.0 - out[pd_col] * (1.0 - default_interest_survival_share)

    annual_el_rate = (out["expected_loss"] / out["amt_credit"]) / (term_years * avg_bal_factor)
    breakeven_apr = (annual_el_rate + cost_of_funds + opex_rate) / interest_survival_factor

    gross_interest = (
        out["amt_credit"] * offered_apr * term_years * avg_bal_factor * interest_survival_factor
    )
    funding_and_opex = out["amt_credit"] * (cost_of_funds + opex_rate) * term_years * avg_bal_factor
    expected_net_profit = gross_interest - funding_and_opex - out["expected_loss"]

    out["term_years"] = term_years
    out["avg_bal_factor"] = avg_bal_factor
    out["interest_survival_factor"] = interest_survival_factor
    out["breakeven_apr"] = breakeven_apr
    out["gross_interest_income"] = gross_interest
    out["funding_and_opex"] = funding_and_opex
    out["expected_net_profit"] = expected_net_profit
    return out