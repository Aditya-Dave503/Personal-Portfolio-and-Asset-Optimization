from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


OptimizationMode = Literal["black_litterman", "max_sharpe", "min_variance"]
AssetCode = Literal["NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"]


class PortfolioOptimizeRequest(BaseModel):
    investment_amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    optimization_mode: OptimizationMode = Field(
        default="black_litterman",
        json_schema_extra={"examples": ["max_sharpe"]},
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
    asset_code: str
    asset_name: str
    category: str
    risk_level: str
    weight_percent: Decimal
    allocated_amount: Decimal
    ml_expected_annual_return_pct: Decimal | None = None

    model_config = {"from_attributes": True}


class PortfolioRead(BaseModel):
    id: int
    user_id: int
    investment_amount: Decimal
    risk_score: int
    optimization_mode: OptimizationMode
    ml_status: str
    method: str
    expected_annual_return_pct: Decimal | None = None
    expected_annual_volatility_pct: Decimal | None = None
    sharpe_ratio: Decimal | None = None
    value_at_risk_1m_95pct: Decimal | None = None
    value_at_risk_1m_99pct: Decimal | None = None
    conditional_var_1m_95pct: Decimal | None = None
    var_99_constraint_status: str | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class PortfolioDetailRead(PortfolioRead):
    allocations: list[PortfolioAllocationRead] = Field(default_factory=list)


class PortfolioComparisonItemRead(BaseModel):
    asset_code: str
    current_value: Decimal
    recommended_value: Decimal
    difference: Decimal


class PortfolioComparisonRead(BaseModel):
    portfolio_id: int
    net_worth: Decimal
    items: list[PortfolioComparisonItemRead]
