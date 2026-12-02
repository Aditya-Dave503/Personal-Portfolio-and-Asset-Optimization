from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from core.database import get_db
from core.security import get_current_user_id
from schemas.portfolio import (
    PortfolioAllocationRead,
    PortfolioComparisonRead,
    PortfolioDetailRead,
    PortfolioOptimizeRequest,
    PortfolioRead,
)
from services.portfolio_comparison_service import (
    PortfolioNotFoundError,
    PortfolioQueryValidationError,
    calculate_net_worth,
    compare_portfolio_with_holdings,
    get_portfolio_detail,
    get_portfolio_history,
)
from services.portfolio_service import (
    PortfolioOptimizationError,
    PortfolioValidationError,
    RiskProfileNotFoundError,
    create_optimized_portfolio,
)


router = APIRouter(prefix="/portfolios", tags=["Portfolios"])


@router.post(
    "/optimize",
    response_model=PortfolioDetailRead,
    status_code=201,
    summary="Optimize a portfolio",
    description="Run the ML portfolio optimizer for the authenticated user.",
    responses={201: {"description": "Generated portfolio"}},
)
def optimize_portfolio(
    data: PortfolioOptimizeRequest,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        portfolio = create_optimized_portfolio(
            db, user_id, data.investment_amount, data.optimization_mode
        )
        return get_portfolio_detail(db, user_id, portfolio.id)
    except (PortfolioValidationError, PortfolioOptimizationError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RiskProfileNotFoundError as exc:
        raise HTTPException(
            status_code=422,
            detail="Risk profile not found. Please configure your risk profile first.",
        ) from exc


@router.get("/", response_model=list[PortfolioRead], summary="List portfolios")
def list_portfolios(
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        return get_portfolio_history(db, user_id)
    except PortfolioQueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{portfolio_id}", response_model=PortfolioDetailRead, summary="Get a portfolio")
def get_portfolio(
    portfolio_id: int,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        return get_portfolio_detail(db, user_id, portfolio_id)
    except PortfolioNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Portfolio not found") from exc
    except PortfolioQueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/{portfolio_id}/allocations",
    response_model=list[PortfolioAllocationRead],
    summary="Get portfolio allocations",
)
def get_portfolio_allocations(
    portfolio_id: int,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        portfolio = get_portfolio_detail(db, user_id, portfolio_id)
        return portfolio.allocations
    except PortfolioNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Portfolio not found") from exc
    except PortfolioQueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/{portfolio_id}/comparison",
    response_model=PortfolioComparisonRead,
    summary="Compare portfolio with current holdings",
)
def get_portfolio_comparison(
    portfolio_id: int,
    user_id: int = Depends(get_current_user_id),
    db: Session = Depends(get_db),
):
    try:
        items = compare_portfolio_with_holdings(db, user_id, portfolio_id)
        net_worth = calculate_net_worth(db, user_id)
        return {
            "portfolio_id": portfolio_id,
            "net_worth": net_worth,
            "items": items,
        }
    except PortfolioNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Portfolio not found") from exc
    except PortfolioQueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
