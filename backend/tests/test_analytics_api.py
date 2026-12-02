from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.database import Base, get_db
from core.security import get_current_user_id
from main import app
from models import Holding, RiskProfile, User


@pytest.fixture
def db_and_users():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = TestingSession()

    user1 = User(email="analytics1@example.com", password_hash="hash1")
    user2 = User(email="analytics2@example.com", password_hash="hash2")
    session.add_all([user1, user2])
    session.commit()
    session.refresh(user1)
    session.refresh(user2)

    profile = RiskProfile(
        user_id=user1.id,
        calculated_risk_score=6,
        max_loss_amount=20000,
        max_loss_percentage=20.00,
        investment_horizon_years=7,
    )
    session.add(profile)
    session.commit()

    try:
        yield session, user1, user2
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def client(db_and_users):
    session, user1, _ = db_and_users
    app.dependency_overrides[get_db] = lambda: session
    app.dependency_overrides[get_current_user_id] = lambda: user1.id
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_analytics_requires_authentication(db_and_users):
    session, _, _ = db_and_users
    app.dependency_overrides[get_db] = lambda: session
    app.dependency_overrides.pop(get_current_user_id, None)
    with TestClient(app) as unauth_client:
        resp = unauth_client.get("/api/v1/analytics/market-outlook")
        assert resp.status_code == 401
    app.dependency_overrides.clear()


def test_market_outlook_returns_regime_and_forecasts(client):
    resp = client.get("/api/v1/analytics/market-outlook")
    assert resp.status_code == 200
    data = resp.json()
    assert "regime" in data and "forecasts" in data
    assert data["regime"]["active_regime"] in {"Low-Vol Bull", "High-Vol Bear"}
    for asset in ("NIFTY_EQUITIES", "MUTUAL_FUNDS", "MCX_GOLD", "GOVT_10Y_GSEC"):
        assert asset in data["forecasts"]


def test_goal_simulation_returns_monte_carlo_and_inflation(client):
    resp = client.post(
        "/api/v1/analytics/goals/simulate",
        json={
            "target_amount": 1500000,
            "initial_capital": 200000,
            "monthly_sip": 12000,
            "horizon_years": 5,
            "expected_annual_return_pct": 12.0,
            "annual_volatility_pct": 14.0,
            "cpi_inflation_rate_pct": 5.5,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    sim = data["simulation"]
    inf = data["inflation"]
    assert 0.0 <= sim["probability_of_success_pct"] <= 100.0
    assert sim["percentile_10_wealth"] <= sim["percentile_50_wealth"] <= sim["percentile_90_wealth"]
    assert len(sim["sample_trajectories"]) == 10
    assert inf["real_purchasing_power_today"] < inf["nominal_future_wealth"]
    assert inf["inflation_adjusted_target_inr"] > 1500000


def test_portfolio_insights_and_rebalance_and_user_isolation(client, db_and_users):
    session, user1, user2 = db_and_users

    opt_resp = client.post(
        "/api/v1/portfolios/optimize",
        json={"investment_amount": "100000.00", "optimization_mode": "max_sharpe"},
    )
    assert opt_resp.status_code == 201
    portfolio_id = opt_resp.json()["id"]

    # Rebalance with no holdings returns clean empty state
    reb_empty = client.get(f"/api/v1/analytics/portfolios/{portfolio_id}/rebalance")
    assert reb_empty.status_code == 200
    assert reb_empty.json()["has_holdings"] is False

    # Add skewed holding and check drift/orders
    session.add(
        Holding(
            user_id=user1.id,
            asset_code="NIFTY_EQUITIES",
            asset_class="Equities",
            instrument_name="Nifty 50 ETF",
            quantity=Decimal("10"),
            purchase_value=Decimal("80000.00"),
            current_value=Decimal("90000.00"),
        )
    )
    session.commit()

    reb = client.get(f"/api/v1/analytics/portfolios/{portfolio_id}/rebalance")
    assert reb.status_code == 200
    reb_data = reb.json()
    assert reb_data["has_holdings"] is True
    assert reb_data["rebalance_triggered"] is True
    assert len(reb_data["instructions"]) == 4

    insights = client.get(f"/api/v1/analytics/portfolios/{portfolio_id}/insights")
    assert insights.status_code == 200
    ins_data = insights.json()
    assert ins_data["portfolio_id"] == portfolio_id
    assert "modified_var" in ins_data["tail_risk"]
    assert ins_data["inflation"]["horizon_years"] == 7
    assert ins_data["crisis_stress_test"]["crisis_key"] == "2020_COVID"
    assert len(ins_data["hrp_benchmark"]) == 4
    assert len(ins_data["xai_explanations"]) >= 1

    # User2 cannot access User1's portfolio insights or rebalance
    app.dependency_overrides[get_current_user_id] = lambda: user2.id
    assert client.get(f"/api/v1/analytics/portfolios/{portfolio_id}/insights").status_code == 404
    assert client.get(f"/api/v1/analytics/portfolios/{portfolio_id}/rebalance").status_code == 404
