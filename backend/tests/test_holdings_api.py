from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from core.database import Base, get_db
from core.security import get_current_user_id
from main import app
from models import User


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

    user1 = User(email="holdings1@example.com", password_hash="hash1")
    user2 = User(email="holdings2@example.com", password_hash="hash2")
    session.add_all([user1, user2])
    session.commit()
    session.refresh(user1)
    session.refresh(user2)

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


def payload(**updates):
    return {
        "asset_code": "NIFTY_EQUITIES",
        "asset_class": "Equities",
        "instrument_name": "Nifty 50 ETF",
        "quantity": "4.500000",
        "purchase_value": "12000.00",
        "current_value": "13500.00",
        **updates,
    }


def test_create_list_get_update_delete_holdings_persists_in_db(client):
    create_resp = client.post("/api/v1/holdings/", json=payload())
    assert create_resp.status_code == 201
    created = create_resp.json()
    holding_id = created["id"]
    assert created["asset_code"] == "NIFTY_EQUITIES"
    assert created["instrument_name"] == "Nifty 50 ETF"
    assert Decimal(str(created["purchase_value"])) == Decimal("12000.00")
    assert Decimal(str(created["current_value"])) == Decimal("13500.00")

    list_resp = client.get("/api/v1/holdings/")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1
    assert list_resp.json()[0]["id"] == holding_id

    get_resp = client.get(f"/api/v1/holdings/{holding_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == holding_id

    update_resp = client.put(
        f"/api/v1/holdings/{holding_id}",
        json={
            "instrument_name": "Updated Nifty 50 ETF",
            "current_value": "14200.00",
        },
    )
    assert update_resp.status_code == 200
    updated = update_resp.json()
    assert updated["instrument_name"] == "Updated Nifty 50 ETF"
    assert Decimal(str(updated["current_value"])) == Decimal("14200.00")
    assert Decimal(str(updated["purchase_value"])) == Decimal("12000.00")

    del_resp = client.delete(f"/api/v1/holdings/{holding_id}")
    assert del_resp.status_code == 204
    assert client.get(f"/api/v1/holdings/{holding_id}").status_code == 404
    assert client.get("/api/v1/holdings/").json() == []


def test_holdings_are_scoped_to_authenticated_user(db_and_users):
    session, user1, user2 = db_and_users
    app.dependency_overrides[get_db] = lambda: session
    app.dependency_overrides[get_current_user_id] = lambda: user1.id

    with TestClient(app) as c:
        created = c.post("/api/v1/holdings/", json=payload()).json()
        holding_id = created["id"]

        app.dependency_overrides[get_current_user_id] = lambda: user2.id
        assert c.get("/api/v1/holdings/").json() == []
        assert c.get(f"/api/v1/holdings/{holding_id}").status_code == 404
        assert c.put(f"/api/v1/holdings/{holding_id}", json={"current_value": "100.00"}).status_code == 404
        assert c.delete(f"/api/v1/holdings/{holding_id}").status_code == 404

    app.dependency_overrides.clear()


@pytest.mark.parametrize("invalid", [
    {"purchase_value": "1.001"},
    {"asset_code": "INVALID CODE!"},
    {"quantity": "0"},
    {"current_value": "-1"},
])
def test_invalid_holding_payload_is_rejected(client, invalid):
    assert client.post("/api/v1/holdings/", json=payload(**invalid)).status_code == 422


def test_empty_update_is_rejected(client):
    assert client.put("/api/v1/holdings/3", json={}).status_code == 422


def test_holding_routes_require_authentication():
    app.dependency_overrides.clear()
    with TestClient(app) as c:
        assert c.get("/api/v1/holdings/").status_code in (401, 403)
