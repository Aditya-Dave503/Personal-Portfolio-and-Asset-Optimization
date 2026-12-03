"""
Comprehensive Unit & White-Box Branch Coverage Suite for Backend Core, Services & Questionnaire.
Targets 100% statement/branch coverage on core.risk_math, core.security, services.*, and questionnaire.
"""

from datetime import date, timedelta
from decimal import Decimal
import math
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
import pytest

from core.risk_math import (
    calculate_max_loss_amount,
    calculate_max_loss_percentage,
    percentage_to_decimal_fraction,
    resolve_effective_loss_bounds,
    to_finite_decimal,
)
from core.security import create_access_token, get_current_user_id, hash_password, verify_access_token, verify_password
from questionnaire.risk_questionnaire import get_risk_questions
from schemas.auth import RegisterRequest
from schemas.goal import GoalCreate, GoalUpdate
from schemas.risk_profile import RiskProfileCreate, RiskProfileUpdate
from services import (
    goal_service,
    holding_service,
    portfolio_comparison_service,
    portfolio_service,
    risk_profile_service,
    user_service,
)


def _valid_ml_result(amount="100000.00", risk_score=5):
    return {
        "investment_amount": amount,
        "risk_score": risk_score,
        "method": "Black-Litterman",
        "expected_annual_return_pct": "11.50",
        "expected_annual_volatility_pct": "13.20",
        "sharpe_ratio": "0.38",
        "value_at_risk_1m_95pct": "5.10",
        "value_at_risk_1m_99pct": "7.80",
        "conditional_var_1m_95pct": "6.50",
        "var_99_constraint_status": "SATISFIED",
        "allocations": [
            {
                "asset_code": "NIFTY_EQUITIES",
                "asset_name": "Nifty 50",
                "category": "Equities",
                "risk_level": "High",
                "weight_percent": "25.00",
                "allocated_amount": "25000.00",
                "ml_expected_annual_return_pct": "14.00",
            },
            {
                "asset_code": "MUTUAL_FUNDS",
                "asset_name": "Mutual Funds",
                "category": "Active",
                "risk_level": "Moderate",
                "weight_percent": "25.00",
                "allocated_amount": "25000.00",
                "ml_expected_annual_return_pct": "12.00",
            },
            {
                "asset_code": "MCX_GOLD",
                "asset_name": "MCX Gold",
                "category": "Metals",
                "risk_level": "Moderate",
                "weight_percent": "25.00",
                "allocated_amount": "25000.00",
                "ml_expected_annual_return_pct": "9.00",
            },
            {
                "asset_code": "GOVT_10Y_GSEC",
                "asset_name": "10Y G-Sec",
                "category": "Debt",
                "risk_level": "Low",
                "weight_percent": "25.00",
                "allocated_amount": "25000.00",
                "ml_expected_annual_return_pct": "7.00",
            },
        ],
    }


def test_risk_math_all_branches():
    with pytest.raises(ValueError):
        to_finite_decimal(True, "x")
    with pytest.raises(ValueError):
        to_finite_decimal("not-a-number", "x")
    with pytest.raises(ValueError):
        to_finite_decimal(float("nan"), "x")

    assert percentage_to_decimal_fraction(25) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        percentage_to_decimal_fraction(0)
    with pytest.raises(ValueError):
        percentage_to_decimal_fraction(101)

    with pytest.raises(ValueError):
        resolve_effective_loss_bounds(0, 100)
    with pytest.raises(ValueError):
        resolve_effective_loss_bounds(1000, 100, stored_max_loss_percentage=0)
    with pytest.raises(ValueError):
        resolve_effective_loss_bounds(1000, None, stored_max_loss_percentage=None)
    with pytest.raises(ValueError):
        calculate_max_loss_percentage(0, 1000)
    with pytest.raises(ValueError):
        calculate_max_loss_amount(0, 10)


def test_security_jwt_edge_branches(monkeypatch):
    import core.security as sec

    hashed = hash_password("RightPassword!")
    assert verify_password("RightPassword!", hashed) is True
    assert verify_password("WrongPassword!", hashed) is False

    monkeypatch.setattr(sec.jwt, "decode", lambda *a, **kw: {"exp": 9999999999})
    with pytest.raises(HTTPException) as exc_info:
        verify_access_token("token-no-sub")
    assert exc_info.value.status_code == 401

    monkeypatch.undo()
    tok = create_access_token(77)
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=tok)
    assert get_current_user_id(creds) == 77


def test_questionnaire_and_user_and_goal_services(isolated_db):
    qs = get_risk_questions()
    assert qs["questionnaire_version"] == "1.0"
    assert len(qs["questions"]) == 5

    u = user_service.create_user(isolated_db, RegisterRequest(email="unit@example.com", password="Password123!"))
    assert user_service.get_user_by_email(isolated_db, "unit@example.com").id == u.id
    assert user_service.get_user_by_id(isolated_db, u.id).email == "unit@example.com"

    g = goal_service.create_goal(
        isolated_db,
        u.id,
        GoalCreate(
            name="House",
            category="house_down_payment",
            target_amount=Decimal("500000.00"),
            target_date=date.today() + timedelta(days=365),
        ),
    )
    assert len(goal_service.get_goals(isolated_db, u.id)) == 1
    assert goal_service.get_goal(isolated_db, u.id, g.id).name == "House"
    updated = goal_service.update_goal(isolated_db, g, GoalUpdate(name="New House"))
    assert updated.name == "New House"
    goal_service.delete_goal(isolated_db, updated)
    assert goal_service.get_goals(isolated_db, u.id) == []


def test_holding_service_all_validation_and_rollback_branches(isolated_db):
    u = user_service.create_user(isolated_db, RegisterRequest(email="hold@example.com", password="Password123!"))
    base = dict(
        asset_code="NIFTY_EQUITIES",
        asset_class="Equities",
        instrument_name="Nifty ETF",
        quantity="5",
        purchase_value="1000.00",
        current_value="1200.00",
    )

    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({"asset_code": "X"})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "asset_code": 123})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "asset_code": "BAD-CODE!"})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "asset_class": "   "})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "quantity": True})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "quantity": "abc"})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "quantity": float("inf")})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service._validate_holding_data({**base, "purchase_value": "-1"})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service.create_holding(isolated_db, True, **base)

    h = holding_service.create_holding(isolated_db, u.id, **base)
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service.update_holding(isolated_db, u.id, h.id, {})
    with pytest.raises(holding_service.HoldingValidationError):
        holding_service.update_holding(isolated_db, u.id, h.id, {"unknown": 1})

    # Rollback coverage via failing mock session
    fake_db = MagicMock()
    fake_db.commit.side_effect = RuntimeError("db err")
    with pytest.raises(RuntimeError):
        holding_service.create_holding(fake_db, 1, **base)
    assert fake_db.rollback.called

    fake_db2 = MagicMock()
    fake_db2.query.return_value.filter.return_value.first.return_value = h
    fake_db2.commit.side_effect = RuntimeError("db err")
    with pytest.raises(RuntimeError):
        holding_service.update_holding(fake_db2, u.id, h.id, {"instrument_name": "Updated"})
    assert fake_db2.rollback.called
    with pytest.raises(RuntimeError):
        holding_service.delete_holding(fake_db2, u.id, h.id)


def test_portfolio_comparison_and_portfolio_service_all_branches(isolated_db, monkeypatch):
    with pytest.raises(portfolio_comparison_service.PortfolioQueryValidationError):
        portfolio_comparison_service.get_portfolio_detail(isolated_db, 1, -5)

    # Exercise all _validate_ml_result branches
    inv = Decimal("100000.00")
    assert portfolio_service._validate_ml_result(_valid_ml_result(), inv, 5)

    with pytest.raises(portfolio_service.PortfolioValidationError):
        portfolio_service._to_decimal(True, "x")
    with pytest.raises(portfolio_service.PortfolioValidationError):
        portfolio_service._to_decimal(float("nan"), "x")
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result("bad", inv, 5)
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result({}, inv, 5)

    bad = _valid_ml_result()
    bad["investment_amount"] = "200000.00"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["risk_score"] = 9
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["method"] = " "
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["expected_annual_volatility_pct"] = "-1.0"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["var_99_constraint_status"] = "UNKNOWN"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"] = []
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0] = "not-a-dict"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0].pop("asset_name")
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0]["asset_code"] = "SLV"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0]["category"] = ""
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0]["weight_percent"] = "120.00"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0]["allocated_amount"] = "-10.00"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0]["allocated_amount"] = "10.00"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    bad["allocations"][0]["weight_percent"] = "10.00"
    bad["allocations"][0]["allocated_amount"] = "10000.00"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    bad = _valid_ml_result()
    for item in bad["allocations"]:
        item["allocated_amount"] = "25000.05"
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(bad, inv, 5)

    # White-box check for defensive non-finite expected return check (line 167)
    real_to_decimal = portfolio_service._to_decimal
    def _nan_on_expected_return(val, field_name):
        if field_name == "allocation expected return":
            return Decimal("NaN")
        return real_to_decimal(val, field_name)
    monkeypatch.setattr(portfolio_service, "_to_decimal", _nan_on_expected_return)
    with pytest.raises(portfolio_service.PortfolioOptimizationError):
        portfolio_service._validate_ml_result(_valid_ml_result(), inv, 5)
    monkeypatch.undo()

    # Validation guards in create_optimized_portfolio
    with pytest.raises(portfolio_service.PortfolioValidationError):
        portfolio_service.create_optimized_portfolio(isolated_db, 0, "1000")
    with pytest.raises(portfolio_service.PortfolioValidationError):
        portfolio_service.create_optimized_portfolio(isolated_db, 1, "1000000000000.00")
    with pytest.raises(portfolio_service.PortfolioValidationError):
        portfolio_service.create_optimized_portfolio(isolated_db, 1, "1000", 123)

    # Saved risk score invalid branch
    u = user_service.create_user(isolated_db, RegisterRequest(email="ps@example.com", password="Password123!"))
    rp = SimpleNamespace(calculated_risk_score=15, max_loss_amount=10000, max_loss_percentage=10, investment_horizon_years=5)
    monkeypatch.setattr(isolated_db, "query", lambda *a: MagicMock(filter=lambda *b: MagicMock(first=lambda: rp)))
    with pytest.raises(portfolio_service.PortfolioValidationError):
        portfolio_service.create_optimized_portfolio(isolated_db, u.id, "100000.00")


def test_risk_profile_service_all_branches(isolated_db, monkeypatch):
    monkeypatch.setattr(risk_profile_service, "get_calculated_risk_score", lambda **kw: 6)
    u = user_service.create_user(isolated_db, RegisterRequest(email="rps@example.com", password="Password123!"))

    # Validation helpers
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service._validate_horizon(0)
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service._validate_max_loss_amount(-1)
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service._validate_max_loss_percentage(105)
    assert risk_profile_service._validate_max_loss_percentage(None) is None

    # Create with percentage + reference_investment_amount
    rp = risk_profile_service.create_risk_profile(
        isolated_db,
        u.id,
        RiskProfileCreate(reference_investment_amount=100000, max_loss_percentage=15, investment_horizon_years=6),
    )
    assert float(rp.max_loss_amount) == pytest.approx(15000.0)

    # Update with reference_investment_amount + percentage only
    rp2 = risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        RiskProfileUpdate(reference_investment_amount=200000, max_loss_percentage=20),
    )
    assert float(rp2.max_loss_amount) == pytest.approx(40000.0)

    # Update with reference_investment_amount + neither amount nor pct (recomputes pct from existing amount)
    rp3 = risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        RiskProfileUpdate(reference_investment_amount=400000),
    )
    assert float(rp3.max_loss_percentage) == pytest.approx(10.0)

    # Update with amount only (clears pct to None)
    rp4 = risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        RiskProfileUpdate(max_loss_amount=30000),
    )
    assert rp4.max_loss_percentage is None

    # Update horizon only keeping existing amount/pct
    rp5 = risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        RiskProfileUpdate(investment_horizon_years=12),
    )
    assert rp5.investment_horizon_years == 12

    # Rollback on DB commit failure
    monkeypatch.setattr(isolated_db, "commit", lambda: (_ for _ in ()).throw(RuntimeError("commit fail")))
    with pytest.raises(RuntimeError):
        risk_profile_service.update_risk_profile(isolated_db, u.id, RiskProfileUpdate(investment_horizon_years=8))
    isolated_db.rollback()

    # Additional create & update validation branches in risk_profile_service
    monkeypatch.undo()
    monkeypatch.setattr(risk_profile_service, "get_calculated_risk_score", lambda **kw: 6)
    u_extra = user_service.create_user(isolated_db, RegisterRequest(email="rps_extra@example.com", password="Password123!"))
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=10000, max_loss_percentage=None, reference_investment_amount=-5),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=200000, max_loss_percentage=None, reference_investment_amount=100000),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=10000, max_loss_percentage=50, reference_investment_amount=100000),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=None, max_loss_percentage=200, reference_investment_amount=100000),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=None, max_loss_percentage=None, reference_investment_amount=100000),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=None, max_loss_percentage=10, reference_investment_amount=None),
        )

    rp_pct = risk_profile_service.create_risk_profile(
        isolated_db,
        u_extra.id,
        SimpleNamespace(investment_horizon_years=5, max_loss_amount=None, max_loss_percentage=15.0, reference_investment_amount=100000),
    )
    assert float(rp_pct.max_loss_amount) == pytest.approx(15000.0)

    # Force ValueError inside calculate_max_loss_amount defensive branch (lines 147-148)
    u_extra2 = user_service.create_user(isolated_db, RegisterRequest(email="rps_extra2@example.com", password="Password123!"))
    orig_calc_amt = risk_profile_service.calculate_max_loss_amount
    monkeypatch.setattr(risk_profile_service, "calculate_max_loss_amount", lambda *a, **kw: (_ for _ in ()).throw(ValueError("forced amt err")))
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.create_risk_profile(
            isolated_db,
            u_extra2.id,
            SimpleNamespace(investment_horizon_years=5, max_loss_amount=None, max_loss_percentage=15.0, reference_investment_amount=100000),
        )
    monkeypatch.setattr(risk_profile_service, "calculate_max_loss_amount", orig_calc_amt)

    # Empty update & reference amount validation branches (via SimpleNamespace to reach service guards directly)
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.update_risk_profile(isolated_db, u.id, SimpleNamespace(model_fields_set=set()))
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.update_risk_profile(
            isolated_db,
            u.id,
            SimpleNamespace(model_fields_set={"reference_investment_amount"}, reference_investment_amount=-10),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.update_risk_profile(
            isolated_db,
            u.id,
            SimpleNamespace(model_fields_set={"reference_investment_amount", "max_loss_amount"}, reference_investment_amount=100000, max_loss_amount=200000),
        )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.update_risk_profile(
            isolated_db,
            u.id,
            SimpleNamespace(
                model_fields_set={"reference_investment_amount", "max_loss_amount", "max_loss_percentage"},
                reference_investment_amount=100000,
                max_loss_amount=10000,
                max_loss_percentage=50,
            ),
        )
    rp_small = risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        SimpleNamespace(
            model_fields_set={"reference_investment_amount", "max_loss_percentage"},
            reference_investment_amount=1000,
            max_loss_percentage=25,
        ),
    )
    assert float(rp_small.max_loss_amount) == pytest.approx(250.0)
    monkeypatch.setattr(risk_profile_service, "calculate_max_loss_amount", lambda *a, **kw: (_ for _ in ()).throw(ValueError("forced upd amt err")))
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.update_risk_profile(
            isolated_db,
            u.id,
            SimpleNamespace(
                model_fields_set={"reference_investment_amount", "max_loss_percentage"},
                reference_investment_amount=1000,
                max_loss_percentage=25,
            ),
        )
    monkeypatch.setattr(risk_profile_service, "calculate_max_loss_amount", orig_calc_amt)

    # Restore large max_loss_amount so existing amount > new ref_amount raises ValueError branch
    risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        SimpleNamespace(model_fields_set={"max_loss_amount"}, max_loss_amount=30000),
    )
    with pytest.raises(risk_profile_service.RiskProfileValidationError):
        risk_profile_service.update_risk_profile(
            isolated_db,
            u.id,
            SimpleNamespace(model_fields_set={"reference_investment_amount"}, reference_investment_amount=1000),
        )
    rp6 = risk_profile_service.update_risk_profile(
        isolated_db,
        u.id,
        SimpleNamespace(model_fields_set={"max_loss_percentage"}, max_loss_percentage=12.5),
    )
    assert float(rp6.max_loss_percentage) == pytest.approx(12.5)
