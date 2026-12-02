from decimal import Decimal
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.database import Base, get_db
from main import app


@pytest.fixture
def isolated_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    session = TestingSession()

    def override_get_db():
        try:
            yield session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client, session
    app.dependency_overrides.clear()
    session.close()
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_complete_end_to_end_user_workflow(isolated_client):
    client, _ = isolated_client
    email = f"e2e_{uuid.uuid4().hex[:8]}@example.com"
    password = "StrongPassword123!"

    # 1. Register & login
    reg = client.post("/api/v1/auth/register", json={"email": email, "password": password})
    assert reg.status_code == 201

    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == email

    # 2. Create risk profile with consistent amount & percentage (10% of 100,000 = 10,000)
    rp_create = client.post(
        "/api/v1/risk-profiles/",
        headers=headers,
        json={
            "reference_investment_amount": 100000,
            "max_loss_amount": 10000,
            "investment_horizon_years": 2,
        },
    )
    assert rp_create.status_code == 201
    rp1 = rp_create.json()
    assert rp1["max_loss_percentage"] == pytest.approx(10.0)
    assert rp1["max_loss_amount"] == pytest.approx(10000.0)
    conservative_score = rp1["calculated_risk_score"]
    assert 1 <= conservative_score <= 10

    # 3. Edit risk profile to aggressive (30% of 200,000 = 60,000, 25y horizon)
    rp_patch = client.patch(
        "/api/v1/risk-profiles/me",
        headers=headers,
        json={
            "reference_investment_amount": 200000,
            "max_loss_percentage": 30,
            "investment_horizon_years": 25,
        },
    )
    assert rp_patch.status_code == 200
    rp2 = rp_patch.json()
    assert rp2["id"] == rp1["id"]
    assert rp2["max_loss_amount"] == pytest.approx(60000.0)
    assert rp2["max_loss_percentage"] == pytest.approx(30.0)
    assert rp2["calculated_risk_score"] > conservative_score

    # Verify persistence via GET
    rp_get = client.get("/api/v1/risk-profiles/me", headers=headers)
    assert rp_get.status_code == 200
    assert rp_get.json()["calculated_risk_score"] == rp2["calculated_risk_score"]

    # 4. Holdings CRUD: add multiple, edit one, delete one
    h1 = client.post(
        "/api/v1/holdings/",
        headers=headers,
        json={
            "asset_code": "NIFTY_EQUITIES",
            "asset_class": "Equities",
            "instrument_name": "Nifty 50 ETF",
            "quantity": "10",
            "purchase_value": "40000.00",
            "current_value": "45000.00",
        },
    )
    assert h1.status_code == 201
    h1_id = h1.json()["id"]

    h2 = client.post(
        "/api/v1/holdings/",
        headers=headers,
        json={
            "asset_code": "MCX_GOLD",
            "asset_class": "Precious Metals",
            "instrument_name": "SGB Gold",
            "quantity": "5",
            "purchase_value": "20000.00",
            "current_value": "22000.00",
        },
    )
    assert h2.status_code == 201
    h2_id = h2.json()["id"]

    h_update = client.put(
        f"/api/v1/holdings/{h1_id}",
        headers=headers,
        json={"current_value": "50000.00", "instrument_name": "Nifty 50 Bees"},
    )
    assert h_update.status_code == 200
    assert h_update.json()["instrument_name"] == "Nifty 50 Bees"
    assert Decimal(str(h_update.json()["current_value"])) == Decimal("50000.00")

    h_del = client.delete(f"/api/v1/holdings/{h2_id}", headers=headers)
    assert h_del.status_code == 204

    h_list = client.get("/api/v1/holdings/", headers=headers).json()
    assert len(h_list) == 1
    assert h_list[0]["id"] == h1_id

    # 5. Optimize portfolio using updated aggressive risk profile
    p_agg = client.post(
        "/api/v1/portfolios/optimize",
        headers=headers,
        json={"investment_amount": "200000.00", "optimization_mode": "black_litterman"},
    )
    assert p_agg.status_code == 201
    p_agg_data = p_agg.json()
    assert p_agg_data["risk_score"] == rp2["calculated_risk_score"]
    assert len(p_agg_data["allocations"]) == 4

    # 6. Lower risk profile back to conservative & optimize again -> allocations change
    client.patch(
        "/api/v1/risk-profiles/me",
        headers=headers,
        json={
            "reference_investment_amount": 100000,
            "max_loss_percentage": 10,
            "investment_horizon_years": 2,
        },
    )
    p_cons = client.post(
        "/api/v1/portfolios/optimize",
        headers=headers,
        json={"investment_amount": "200000.00", "optimization_mode": "min_variance"},
    )
    assert p_cons.status_code == 201
    p_cons_data = p_cons.json()

    agg_weights = {a["asset_code"]: Decimal(str(a["weight_percent"])) for a in p_agg_data["allocations"]}
    cons_weights = {a["asset_code"]: Decimal(str(a["weight_percent"])) for a in p_cons_data["allocations"]}
    assert cons_weights["GOVT_10Y_GSEC"] > agg_weights["GOVT_10Y_GSEC"]

    # 7. Check portfolio history, allocations, and holdings comparison
    history = client.get("/api/v1/portfolios/", headers=headers).json()
    assert len(history) == 2
    comp = client.get(f"/api/v1/portfolios/{p_cons_data['id']}/comparison", headers=headers).json()
    assert Decimal(str(comp["net_worth"])) == Decimal("50000.00")
    assert len(comp["items"]) == 4
