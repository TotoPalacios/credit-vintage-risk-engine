from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import (
    DEFAULT_COST_OF_FUNDS,
    DEFAULT_MARKET_APR,
    DEFAULT_MAX_APR_CAP,
    DEFAULT_MIN_SCORE_CUTOFF,
    DEFAULT_OPEX_RATE,
    DEFAULT_TARGET_MARGIN,
    FALLBACK_EAD_FACTOR,
    FALLBACK_LGD,
    SCORECARD_ARTIFACT_PATH,
)
from src.economics import compute_unit_economics
from src.scorecard import load_scorecard_artifact, score_applicant


class UnderwriteRequest(BaseModel):
    amt_credit: float = Field(..., gt=0)
    est_term_months: int = Field(24, ge=6, le=60)
    features: dict[str, Any] = Field(default_factory=dict)
    min_score_cutoff: int = Field(DEFAULT_MIN_SCORE_CUTOFF, ge=300, le=900)
    pricing_mode: str = Field("Risk-Based Pricing (Target Margin)")
    base_apr: float = Field(DEFAULT_MARKET_APR, gt=0, le=2.0)
    target_margin: float = Field(DEFAULT_TARGET_MARGIN, ge=0, le=1.0)
    max_apr_cap: float = Field(DEFAULT_MAX_APR_CAP, gt=0, le=2.0)
    cost_of_funds: float = Field(DEFAULT_COST_OF_FUNDS, ge=0, le=1.0)
    opex_rate: float = Field(DEFAULT_OPEX_RATE, ge=0, le=1.0)
    ead_factor: float = Field(FALLBACK_EAD_FACTOR, gt=0, le=1.0)
    lgd: float = Field(FALLBACK_LGD, gt=0, le=1.0)
    haircut_upper_score: int | None = None
    limit_haircut_factor: float = Field(1.0, gt=0, le=1.0)


class ReasonCode(BaseModel):
    feature: str
    bin: str
    points: float
    points_lost_vs_best: float


class UnderwriteResponse(BaseModel):
    decision: str
    pd_hat: float
    credit_score: int
    approved_credit_limit: float
    breakeven_apr: float
    offered_apr: float
    expected_loss: float
    expected_net_profit: float
    reason_codes: list[ReasonCode]


def create_app(artifact_path: Path | None = None) -> FastAPI:
    path = Path(artifact_path) if artifact_path is not None else SCORECARD_ARTIFACT_PATH
    app = FastAPI(title="Credit Vintage Risk Engine API", version="0.3.0")
    artifact_cache: dict[str, Any] = {"artifact": load_scorecard_artifact(path) if path.exists() else None}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": artifact_cache["artifact"] is not None}

    @app.post("/v1/underwrite", response_model=UnderwriteResponse)
    def underwrite(req: UnderwriteRequest) -> UnderwriteResponse:
        if artifact_cache["artifact"] is None:
            if not path.exists():
                raise HTTPException(
                    status_code=503,
                    detail="Scorecard artifact not found. Run python -m src.scorecard first.",
                )
            artifact_cache["artifact"] = load_scorecard_artifact(path)

        scored = score_applicant(req.features, artifact_cache["artifact"], top_n_reasons=3)
        score = int(scored["credit_score"])
        pd_hat = float(scored["pd_hat"])

        approved = score >= req.min_score_cutoff
        apply_haircut = (
            approved
            and req.haircut_upper_score is not None
            and score < req.haircut_upper_score
            and req.limit_haircut_factor < 1.0
        )
        approved_limit = round(req.amt_credit * (req.limit_haircut_factor if apply_haircut else 1.0), 2)
        if not approved:
            decision = "DECLINED"
            approved_limit = 0.0
        elif apply_haircut:
            decision = "APPROVED_WITH_HAIRCUT"
        else:
            decision = "APPROVED"

        econ_credit = approved_limit if approved else req.amt_credit
        ead = econ_credit * req.ead_factor
        el = pd_hat * req.lgd * ead
        row = pd.DataFrame(
            [
                {
                    "amt_credit": econ_credit,
                    "est_term_months": req.est_term_months,
                    "pd_hat": pd_hat,
                    "expected_loss": el,
                }
            ]
        )
        be_df = compute_unit_economics(
            row,
            offered_apr=0.0,
            cost_of_funds=req.cost_of_funds,
            opex_rate=req.opex_rate,
        )
        breakeven_apr = float(be_df["breakeven_apr"].iloc[0])

        if req.pricing_mode == "Flat Market APR":
            offered_apr = req.base_apr
        else:
            offered_apr = min(req.max_apr_cap, max(req.base_apr, breakeven_apr + req.target_margin))

        final_df = compute_unit_economics(
            row,
            offered_apr=offered_apr,
            cost_of_funds=req.cost_of_funds,
            opex_rate=req.opex_rate,
        )
        return UnderwriteResponse(
            decision=decision,
            pd_hat=round(pd_hat, 6),
            credit_score=score,
            approved_credit_limit=approved_limit,
            breakeven_apr=round(breakeven_apr, 4),
            offered_apr=round(offered_apr, 4),
            expected_loss=round(el, 2),
            expected_net_profit=round(float(final_df["expected_net_profit"].iloc[0]), 2),
            reason_codes=[ReasonCode(**r) for r in scored["reason_codes"]],
        )

    return app


app = create_app()
