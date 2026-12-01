from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints


OptimizationMode = Literal["black_litterman", "max_sharpe", "min_variance"]
AssetType = Literal["NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"]


class PortfolioOptimizeRequest(BaseModel):
    investment_amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    optimization_mode: OptimizationMode = Field(
        json_schema_extra={"examples": ["max_sharpe"]}
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"investment_amount": "100000.00", "optimization_mode": "max_sharpe"}
            ]
        }
    }


class PortfolioAllocationRead(BaseModel):
    id: int
    portfolio_id: int
    asset_code: AssetType | str
    asset_name: str | None = None
    category: str | None = None
    risk_level: str | None = None
    weight_percent: Decimal = Field(ge=0, le=100)
    allocated_amount: Decimal = Field(ge=0)
    ml_expected_annual_return_pct: Decimal | None = None

    model_config = {"from_attributes": True}


class PortfolioRead(BaseModel):
    id: int
    user_id: int
    investment_amount: Decimal = Field(gt=0)
    optimization_mode: OptimizationMode
    risk_score: int | None = None
    ml_status: str | None = None
    method: str | None = None
    expected_annual_return_pct: Decimal | None = None
    expected_annual_volatility_pct: Decimal | None = None
    sharpe_ratio: Decimal | None = None
    value_at_risk_1m_95pct: Decimal | None = None
    value_at_risk_1m_99pct: Decimal | None = None
    conditional_var_1m_95pct: Decimal | None = None
    var_99_constraint_status: str | None = None
    created_at: datetime | None = None
    # Legacy optional fields kept for compatibility with existing test mocks
    expected_return: Decimal | None = None
    value_at_risk: Decimal | None = None
    generated_at: datetime | None = None

    model_config = {"from_attributes": True}


class PortfolioDetailRead(PortfolioRead):
    allocations: list[PortfolioAllocationRead] = Field(default_factory=list)


class PortfolioHistoryRead(BaseModel):
    items: list[PortfolioRead]
    total: int


class DashboardRead(BaseModel):
    total_invested: Decimal
    holdings_count: int
    portfolio_count: int


class PortfolioComparisonRead(BaseModel):
    portfolios: list[PortfolioRead]


class ReportRead(BaseModel):
    portfolio: PortfolioDetailRead
    summary: Annotated[str, StringConstraints(min_length=1)]
