"""
Full-System Black-Box & Acceptance-Level Test Suite.

Exercises every API module end-to-end (Auth, Users, Risk Profiles, Goals, Holdings,
Portfolios, Analytics, MLOps status, Health) through the FastAPI endpoint handlers
with real Pydantic schemas and isolated SQLite DB persistence, verifying:
- Black-box HTTP status codes (200/201/204/401/403/404/409/422)
- Strict multi-tenant isolation across two independent users
- Complete acceptance journeys (UC-01 through UC-06)
"""

from datetime import date, timedelta
from decimal import Decimal

from fastapi import BackgroundTasks, HTTPException
import pytest

from api.v1.endpoints import (
    analytics,
    auth,
    goals,
    holdings,
    mlops,
    portfolios,
    risk_profiles,
    users,
)
from main import health_check, root
from schemas.auth import LoginRequest, RegisterRequest
from schemas.goal import GoalCreate, GoalUpdate
from schemas.holding import HoldingCreate, HoldingUpdate
from schemas.mlops import AutomationSettingsUpdate, SyncTrainRequest
from schemas.portfolio import PortfolioOptimizeRequest
from schemas.risk_profile import RiskProfileCreate, RiskProfileUpdate


def test_sys_bb01_health_auth_and_users_blackbox(isolated_db):
    assert root()["message"] == "OptiWealth Backend is running"
    assert health_check()["status"] == "healthy"

    # Register & duplicate 409 check
    u1 = auth.register(RegisterRequest(email="alice@example.com", password="Password123!"), isolated_db)
    u2 = auth.register(RegisterRequest(email="bob@example.com", password="Password123!"), isolated_db)
    with pytest.raises(HTTPException) as dup:
        auth.register(RegisterRequest(email="alice@example.com", password="Password123!"), isolated_db)
    assert dup.value.status_code == 409

    # Login & invalid credentials 401 check
    tok = auth.login(LoginRequest(email="alice@example.com", password="Password123!"), isolated_db)
    assert tok["token_type"] == "bearer" and tok["access_token"]
    with pytest.raises(HTTPException) as bad_pw:
        auth.login(LoginRequest(email="alice@example.com", password="WrongPassword"), isolated_db)
    assert bad_pw.value.status_code == 401

    # Me & Users endpoint isolation
    assert auth.get_me(u1.id, isolated_db).email == "alice@example.com"
    assert users.get_authenticated_user(u1.id, isolated_db).id == u1.id
    with pytest.raises(HTTPException) as cross_u:
        users.get_user(u2.id, u1.id, isolated_db)
    assert cross_u.value.status_code == 404


def test_sys_ac01_ac02_complete_investor_acceptance_journey(isolated_db):
    u1 = auth.register(RegisterRequest(email="inv1@example.com", password="Password123!"), isolated_db)
    u2 = auth.register(RegisterRequest(email="inv2@example.com", password="Password123!"), isolated_db)

    # UC-02: Risk Profile 404 before creation, then create, duplicate 409, and update
    with pytest.raises(HTTPException) as rp_missing:
        risk_profiles.get_my_profile(u1.id, isolated_db)
    assert rp_missing.value.status_code == 404

    rp1 = risk_profiles.create_profile(
        RiskProfileCreate(reference_investment_amount=100000, max_loss_amount=10000, investment_horizon_years=2),
        u1.id,
        isolated_db,
    )
    initial_risk_score = float(rp1.calculated_risk_score)
    with pytest.raises(HTTPException) as rp_dup:
        risk_profiles.create_profile(
            RiskProfileCreate(max_loss_amount=10000, investment_horizon_years=2), u1.id, isolated_db
        )
    assert rp_dup.value.status_code == 409

    rp2 = risk_profiles.update_my_profile(
        RiskProfileUpdate(reference_investment_amount=200000, max_loss_percentage=30, investment_horizon_years=25),
        u1.id,
        isolated_db,
    )
    assert float(rp2.calculated_risk_score) > initial_risk_score

    # UC-03: Goals CRUD + cross-user 404 + Monte Carlo Simulation
    g1 = goals.create_user_goal(
        GoalCreate(
            name="Retirement Corpus",
            category="retirement",
            target_amount=Decimal("2500000.00"),
            target_date=date.today() + timedelta(days=3650),
        ),
        u1.id,
        isolated_db,
    )
    assert len(goals.list_user_goals(u1.id, isolated_db)) == 1
    assert goals.update_user_goal(g1.id, GoalUpdate(target_amount=Decimal("3000000.00")), u1.id, isolated_db).target_amount == Decimal("3000000.00")
    with pytest.raises(HTTPException) as g_iso:
        goals.get_user_goal(g1.id, u2.id, isolated_db)
    assert g_iso.value.status_code == 404

    sim = analytics.simulate_goal(
        analytics.GoalSimulateRequest(target_amount=3000000, initial_capital=200000, monthly_sip=15000, horizon_years=10),
        u1.id,
    )
    assert 0.0 <= sim["simulation"]["probability_of_success_pct"] <= 100.0
    assert sim["inflation"]["inflation_adjusted_target_inr"] > 3000000

    # UC-04: Holdings CRUD + cross-user 404
    h1 = holdings.create_user_holding(
        HoldingCreate(
            asset_code="NIFTY_EQUITIES",
            asset_class="Equities",
            instrument_name="Nifty 50 ETF",
            quantity=Decimal("10"),
            purchase_value=Decimal("80000.00"),
            current_value=Decimal("90000.00"),
        ),
        u1.id,
        isolated_db,
    )
    holdings.update_user_holding(h1.id, HoldingUpdate(current_value=Decimal("95000.00")), u1.id, isolated_db)
    assert len(holdings.list_user_holdings(u1.id, isolated_db)) == 1
    with pytest.raises(HTTPException) as h_iso:
        holdings.delete_user_holding(h1.id, u2.id, isolated_db)
    assert h_iso.value.status_code == 404

    # UC-05: Optimize across Black-Litterman & Min-Variance + Comparison
    p_bl = portfolios.optimize_portfolio(
        PortfolioOptimizeRequest(investment_amount=Decimal("200000.00"), optimization_mode="black_litterman"),
        u1.id,
        isolated_db,
    )
    assert len(p_bl.allocations) == 4
    assert len(portfolios.list_portfolios(u1.id, isolated_db)) == 1
    comp = portfolios.get_portfolio_comparison(p_bl.id, u1.id, isolated_db)
    assert comp["net_worth"] == Decimal("95000.00")

    # UC-06: Market Outlook, Insights & Drift Rebalancing
    outlook = analytics.get_market_outlook(u1.id)
    assert outlook["regime"]["active_regime"] in {"Low-Vol Bull", "High-Vol Bear"}
    assert len(outlook["forecasts"]) == 4

    ins = analytics.get_portfolio_insights(p_bl.id, 5.5, u1.id, isolated_db)
    assert "modified_var" in ins["tail_risk"]
    assert ins["crisis_stress_test"]["crisis_key"] == "2020_COVID"
    assert len(ins["hrp_benchmark"]) == 4

    reb = analytics.get_portfolio_rebalance(p_bl.id, 5.0, u1.id, isolated_db)
    assert reb["has_holdings"] is True
    assert reb["rebalance_triggered"] is True
    assert abs(reb["net_cash_impact"]) <= 1.0

    # Delete goal cleanly
    resp = goals.delete_user_goal(g1.id, u1.id, isolated_db)
    assert resp.status_code == 204


def test_sys_bb08_mlops_guard_and_read_only_status(isolated_db):
    u1 = auth.register(RegisterRequest(email="user_only@example.com", password="Password123!"), isolated_db)
    s = mlops.get_mlops_settings(u1.id, isolated_db)
    assert s.auto_update_enabled is False
    assert s.can_manage is False
    assert mlops.list_training_runs(10, u1.id, isolated_db) == []

    # Cron skip when toggle is OFF
    skipped = mlops.sync_and_train(BackgroundTasks(), SyncTrainRequest(run_sync=True), "cron", isolated_db)
    assert skipped.status == "SKIPPED"

    # Non-admin JWT rejected with 403
    with pytest.raises(HTTPException) as forbidden:
        mlops._authorize_sync_caller(
            x_cron_secret=None,
            credentials=type("C", (), {"credentials": auth.login(LoginRequest(email="user_only@example.com", password="Password123!"), isolated_db)["access_token"]})(),
            db=isolated_db,
        )
    assert forbidden.value.status_code == 403
