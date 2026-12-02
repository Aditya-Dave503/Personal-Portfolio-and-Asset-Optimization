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
import services.portfolio_service as portfolio_service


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

    user1 = User(email="port1@example.com", password_hash="hash1")
    user2 = User(email="port2@example.com", password_hash="hash2")
    session.add_all([user1, user2])
    session.commit()
    session.refresh(user1)
    session.refresh(user2)

    profile = RiskProfile(
        user_id=user1.id,
        calculated_risk_score=6,
        max_loss_amount=10000,
        max_loss_percentage=10.00,
        investment_horizon_years=10,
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


def test_optimize_list_detail_allocations_and_comparison_with_real_ml(client, db_and_users):
    session, user1, _ = db_and_users
    session.add(
        Holding(
            user_id=user1.id,
            asset_code="NIFTY_EQUITIES",
            asset_class="Equities",
            instrument_name="Nifty 50 ETF",
            quantity=Decimal("10"),
            purchase_value=Decimal("25000.00"),
            current_value=Decimal("30000.00"),
        )
    )
    session.commit()

    result = client.post(
        "/api/v1/portfolios/optimize",
        json={"investment_amount": "100000.00", "optimization_mode": "max_sharpe"},
    )
    assert result.status_code == 201
    created = result.json()
    portfolio_id = created["id"]
    assert created["optimization_mode"] == "max_sharpe"
    assert created["ml_status"] == "success"
    assert len(created["allocations"]) == 4
    total_wt = sum(Decimal(str(a["weight_percent"])) for a in created["allocations"])
    assert abs(total_wt - Decimal("100")) <= Decimal("0.01")

    list_resp = client.get("/api/v1/portfolios/")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1
    assert list_resp.json()[0]["id"] == portfolio_id

    detail_resp = client.get(f"/api/v1/portfolios/{portfolio_id}")
    assert detail_resp.status_code == 200
    assert len(detail_resp.json()["allocations"]) == 4

    alloc_resp = client.get(f"/api/v1/portfolios/{portfolio_id}/allocations")
    assert alloc_resp.status_code == 200
    assert len(alloc_resp.json()) == 4

    comp_resp = client.get(f"/api/v1/portfolios/{portfolio_id}/comparison")
    assert comp_resp.status_code == 200
    comp = comp_resp.json()
    assert comp["portfolio_id"] == portfolio_id
    assert Decimal(str(comp["net_worth"])) == Decimal("30000.00")
    assert len(comp["items"]) == 4


def test_optimize_scales_max_loss_percentage_with_investment_amount(client, monkeypatch):
    captured = {}

    def spy_pipeline(**kwargs):
        captured.update(kwargs)
        return {
            "investment_amount": 200000.0,
            "risk_score": 6,
            "risk_profile_category": "Moderate / Balanced",
            "method": "Test",
            "expected_annual_return_pct": 10.0,
            "expected_annual_volatility_pct": 8.0,
            "sharpe_ratio": 0.44,
            "value_at_risk_1m_95pct": 3.0,
            "value_at_risk_1m_99pct": 4.5,
            "conditional_var_1m_95pct": 4.0,
            "var_99_constraint_status": "SATISFIED",
            "allocations": [
                {
                    "asset_code": "NIFTY_EQUITIES",
                    "asset_name": "Nifty 50",
                    "category": "Equities",
                    "risk_level": "High",
                    "weight_percent": 100.0,
                    "allocated_amount": 200000.0,
                    "ml_expected_annual_return_pct": 10.0,
                }
            ],
        }

    monkeypatch.setattr(portfolio_service, "run_pipeline", spy_pipeline)
    resp = client.post(
        "/api/v1/portfolios/optimize",
        json={"investment_amount": "200000.00", "optimization_mode": "black_litterman"},
    )
    assert resp.status_code == 201
    # Profile has max_loss_percentage=10.00 -> 10% of 200,000 is 0.10 fraction (20,000)
    assert captured["max_loss_tolerance_pct"] == pytest.approx(0.10)


@pytest.mark.parametrize("payload_data", [
    {"investment_amount": "0", "optimization_mode": "max_sharpe"},
    {"investment_amount": "-50", "optimization_mode": "max_sharpe"},
    {"investment_amount": "100", "optimization_mode": "unknown"},
])
def test_invalid_optimization_request_is_rejected(client, payload_data):
    assert client.post("/api/v1/portfolios/optimize", json=payload_data).status_code == 422


def test_portfolio_not_found_and_owner_isolation(client, db_and_users):
    session, _, user2 = db_and_users
    created = client.post(
        "/api/v1/portfolios/optimize",
        json={"investment_amount": "100000.00", "optimization_mode": "min_variance"},
    ).json()
    portfolio_id = created["id"]

    assert client.get("/api/v1/portfolios/9999").status_code == 404
    assert client.get("/api/v1/portfolios/9999/allocations").status_code == 404

    app.dependency_overrides[get_current_user_id] = lambda: user2.id
    assert client.get("/api/v1/portfolios/").json() == []
    assert client.get(f"/api/v1/portfolios/{portfolio_id}").status_code == 404


def test_portfolio_routes_require_authentication():
    app.dependency_overrides.clear()
    with TestClient(app) as c:
        assert c.get("/api/v1/portfolios/").status_code in (401, 403)


def test_optimizer_service_failure_returns_422(client, monkeypatch):
    monkeypatch.setattr(
        portfolio_service,
        "run_pipeline",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("optimizer failed")),
    )
    response = client.post(
        "/api/v1/portfolios/optimize",
        json={"investment_amount": "25000", "optimization_mode": "min_variance"},
    )
    assert response.status_code == 422
