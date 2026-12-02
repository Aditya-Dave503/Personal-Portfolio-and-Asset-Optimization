from dataclasses import asdict
import logging
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user_id
from ml.crisis_simulator import simulate_crisis_event
from ml.goal_simulator import simulate_goal_paths
from ml.hrp_optimizer import hrp_optimize
from ml.indian_market_data import get_synchronized_market_data, resolve_data_directory
from ml.inflation_calculator import (
    adjust_portfolio_for_inflation,
    compute_inflation_adjusted_wealth,
)
from ml.ml_engine import extract_asset_features, extract_forward_targets
from ml.predict import predict_all
from ml.rebalancer import calculate_portfolio_drift, generate_rebalancing_orders
from ml.regime_model import get_current_macro_regime
from ml.tail_risk import evaluate_tail_risk
from ml.xai_explainer import explain_asset_prediction
from services.holding_service import get_holdings
from services.portfolio_comparison_service import (
    PortfolioNotFoundError,
    PortfolioQueryValidationError,
    get_portfolio_detail,
)
from services.risk_profile_service import get_risk_profile

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


class GoalSimulateRequest(BaseModel):
    target_amount: float = Field(gt=0)
    initial_capital: float = Field(default=0.0, ge=0)
    monthly_sip: float = Field(default=0.0, ge=0)
    horizon_years: int = Field(ge=1, le=60)
    expected_annual_return_pct: float = Field(default=11.5, ge=-50, le=100)
    annual_volatility_pct: float = Field(default=14.0, ge=0, le=100)
    cpi_inflation_rate_pct: float = Field(default=5.5, ge=-20, le=50)


@router.get("/market-outlook", summary="Get macro regime and live ML asset forecasts")
def get_market_outlook(
    _user_id: int = Depends(get_current_user_id),
) -> dict[str, Any]:
    try:
        data_dir = resolve_data_directory()
        market_df = get_synchronized_market_data(data_dir)
        regime = get_current_macro_regime(market_df["NIFTY_EQUITIES"])
        forecasts = predict_all()
        return {"regime": regime, "forecasts": forecasts}
    except Exception as exc:
        logger.exception("Failed to compute market outlook")
        raise HTTPException(
            status_code=503,
            detail="Market outlook analytics are currently unavailable.",
        ) from exc


@router.post("/goals/simulate", summary="Run Monte Carlo goal and inflation simulation")
def simulate_goal(
    payload: GoalSimulateRequest,
    _user_id: int = Depends(get_current_user_id),
) -> dict[str, Any]:
    expected_return = payload.expected_annual_return_pct / 100.0
    annual_vol = payload.annual_volatility_pct / 100.0
    cpi_rate = payload.cpi_inflation_rate_pct / 100.0

    try:
        simulation = simulate_goal_paths(
            initial_capital=payload.initial_capital,
            target_amount=payload.target_amount,
            horizon_years=payload.horizon_years,
            expected_annual_return=expected_return,
            annual_volatility=annual_vol,
            monthly_sip=payload.monthly_sip,
            n_simulations=1000,
            random_seed=42,
        )
        projection = compute_inflation_adjusted_wealth(
            starting_capital=payload.initial_capital,
            annual_nominal_return=expected_return,
            horizon_years=payload.horizon_years,
            annual_inflation_rate=cpi_rate,
            monthly_sip=payload.monthly_sip,
        )
        inflation_dict = asdict(projection)
        inflation_dict["inflation_adjusted_target_inr"] = round(
            payload.target_amount * ((1.0 + cpi_rate) ** payload.horizon_years),
            2,
        )
        return {"simulation": simulation, "inflation": inflation_dict}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Goal simulation failed")
        raise HTTPException(status_code=503, detail="Goal simulation failed.") from exc


@router.get(
    "/portfolios/{portfolio_id}/insights",
    summary="Get tail risk, inflation, crisis stress-test, XAI, and HRP insights",
)
def get_portfolio_insights(
    portfolio_id: int,
    cpi_inflation_rate_pct: float = Query(default=5.5, ge=0.0, le=30.0),
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        portfolio = get_portfolio_detail(db, user_id, portfolio_id)
    except PortfolioNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Portfolio not found") from exc
    except PortfolioQueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    weights = {
        alloc.asset_code: float(alloc.weight_percent) / 100.0
        for alloc in portfolio.allocations
    }
    if not weights:
        raise HTTPException(status_code=422, detail="Portfolio has no allocations")

    risk_profile = get_risk_profile(db, user_id)
    horizon_years = (
        int(risk_profile.investment_horizon_years)
        if risk_profile and risk_profile.investment_horizon_years
        else 5
    )

    data_dir = resolve_data_directory()
    market_df = get_synchronized_market_data(data_dir)
    weights_vec = np.array([weights.get(col, 0.0) for col in market_df.columns], dtype=float)
    if weights_vec.sum() > 0:
        weights_vec = weights_vec / weights_vec.sum()
    port_returns = market_df.to_numpy() @ weights_vec

    tail_risk = evaluate_tail_risk(port_returns, alpha=0.05)

    nominal_ret = float(portfolio.expected_annual_return_pct or 0.0) / 100.0
    inflation = adjust_portfolio_for_inflation(
        nominal_expected_return=nominal_ret,
        current_wealth=float(portfolio.investment_amount),
        horizon_years=horizon_years,
        cpi_inflation_rate=cpi_inflation_rate_pct / 100.0,
    )

    crisis_stress_test = None
    try:
        crisis_stress_test = simulate_crisis_event(
            portfolio_weights=weights,
            crisis_key="2020_COVID",
            local_market_df=market_df,
        )
    except Exception:
        logger.warning("2020_COVID crisis simulation failed for portfolio %s", portfolio_id)

    hrp_raw = hrp_optimize(market_df)
    hrp_benchmark = {asset: round(w * 100.0, 2) for asset, w in hrp_raw.items()}

    xai_explanations = []
    for alloc in portfolio.allocations:
        asset_code = alloc.asset_code
        if asset_code not in market_df.columns:
            continue
        try:
            feats = extract_asset_features(market_df[asset_code])
            targets = extract_forward_targets(market_df[asset_code], horizon_days=21)
            labeled = pd.concat([feats, targets], axis=1).dropna()
            feature_cols = [c for c in feats.columns if c in labeled.columns]
            xai_explanations.append(
                explain_asset_prediction(
                    asset_name=asset_code,
                    latest_feature_vector=feats.dropna().iloc[[-1]],
                    historical_X=labeled[feature_cols].tail(252),
                    historical_y=labeled[targets.name].tail(252),
                    top_k=3,
                )
            )
        except Exception:
            logger.warning("XAI explanation failed for asset %s", asset_code)

    return {
        "portfolio_id": portfolio_id,
        "tail_risk": tail_risk,
        "inflation": inflation,
        "crisis_stress_test": crisis_stress_test,
        "hrp_benchmark": hrp_benchmark,
        "xai_explanations": xai_explanations,
    }


@router.get(
    "/portfolios/{portfolio_id}/rebalance",
    summary="Compute portfolio drift and self-financing rebalance orders",
)
def get_portfolio_rebalance(
    portfolio_id: int,
    threshold_pct: float = Query(default=5.0, gt=0.0, le=50.0),
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        portfolio = get_portfolio_detail(db, user_id, portfolio_id)
    except PortfolioNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Portfolio not found") from exc
    except PortfolioQueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    target_weights = {
        alloc.asset_code: float(alloc.weight_percent) / 100.0
        for alloc in portfolio.allocations
    }
    if not target_weights:
        raise HTTPException(status_code=422, detail="Portfolio has no allocations")

    holdings = get_holdings(db, user_id)
    current_holdings: dict[str, float] = {}
    for holding in holdings:
        current_holdings[holding.asset_code] = (
            current_holdings.get(holding.asset_code, 0.0) + float(holding.current_value)
        )

    total_value = sum(current_holdings.values())
    if total_value <= 0:
        return {
            "portfolio_id": portfolio_id,
            "has_holdings": False,
            "rebalance_triggered": False,
            "threshold_pct": threshold_pct,
            "max_drift_pct": 0.0,
            "observed_drift_pct": 0.0,
            "total_portfolio_value_inr": 0.0,
            "orders_count": 0,
            "orders": [],
            "trade_instructions": [],
            "instructions": [],
            "status": "NO_HOLDINGS_RECORDED",
        }

    plan = calculate_portfolio_drift(
        current_holdings=current_holdings,
        target_weights=target_weights,
        threshold_pct=threshold_pct,
    )
    orders_summary = generate_rebalancing_orders(
        current_holdings=current_holdings,
        target_weights=target_weights,
        drift_threshold_pct=threshold_pct,
    )
    return {
        "portfolio_id": portfolio_id,
        "has_holdings": True,
        "max_drift_pct": plan.max_drift_pct,
        "net_cash_impact": plan.net_cash_impact,
        "instructions": [asdict(inst) for inst in plan.instructions],
        **orders_summary,
    }
