import uuid
import pytest
import services.risk_profile_service as risk_profile_service


@pytest.fixture(autouse=True)
def mock_risk_scoring(monkeypatch):
    def _mock_score(investment_horizon_years, max_loss_amount, **kwargs):
        return 9 if investment_horizon_years >= 20 else 7

    monkeypatch.setattr(
        risk_profile_service,
        "get_calculated_risk_score",
        _mock_score,
    )


def get_auth_token(client):
    email = f"riskprofile_{uuid.uuid4().hex}@example.com"

    client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": "TestPassword123"
        }
    )

    login_response = client.post(
        "/api/v1/auth/login",
        json={
            "email": email,
            "password": "TestPassword123"
        }
    )

    return login_response.json()["access_token"]


def test_create_risk_profile(client):
    token = get_auth_token(client)

    response = client.post(
        "/api/v1/risk-profiles/",
        headers={
            "Authorization": f"Bearer {token}"
        },
        json={
            "max_loss_amount": 50000,
            "investment_horizon_years": 10
        }
    )

    assert response.status_code == 201

    data = response.json()

    assert data["max_loss_amount"] == 50000
    assert data["investment_horizon_years"] == 10
    assert data["calculated_risk_score"] == 7


def test_get_risk_profile(client):
    token = get_auth_token(client)

    client.post(
        "/api/v1/risk-profiles/",
        headers={
            "Authorization": f"Bearer {token}"
        },
        json={
            "max_loss_amount": 50000,
            "investment_horizon_years": 10
        }
    )

    response = client.get(
        "/api/v1/risk-profiles/me",
        headers={
            "Authorization": f"Bearer {token}"
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["max_loss_amount"] == 50000
    assert data["investment_horizon_years"] == 10


def test_update_risk_profile(client):
    token = get_auth_token(client)
    headers = {"Authorization": f"Bearer {token}"}

    created = client.post(
        "/api/v1/risk-profiles/",
        headers=headers,
        json={
            "reference_investment_amount": 100000,
            "max_loss_amount": 10000,
            "investment_horizon_years": 5,
        },
    )
    assert created.status_code == 201
    created_data = created.json()
    assert created_data["calculated_risk_score"] == 7
    assert created_data["max_loss_percentage"] == pytest.approx(10.0)

    updated = client.patch(
        "/api/v1/risk-profiles/me",
        headers=headers,
        json={
            "reference_investment_amount": 200000,
            "max_loss_percentage": 25.0,
            "investment_horizon_years": 25,
        },
    )
    assert updated.status_code == 200
    updated_data = updated.json()
    assert updated_data["id"] == created_data["id"]
    assert updated_data["max_loss_amount"] == pytest.approx(50000.0)
    assert updated_data["max_loss_percentage"] == pytest.approx(25.0)
    assert updated_data["investment_horizon_years"] == 25
    assert updated_data["calculated_risk_score"] == 9

    fetched = client.get("/api/v1/risk-profiles/me", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["calculated_risk_score"] == 9


def test_risk_profile_without_token(client):
    response = client.get(
        "/api/v1/risk-profiles/me"
    )

    assert response.status_code in (401, 403)


def test_duplicate_risk_profile(client):
    token = get_auth_token(client)

    headers = {
        "Authorization": f"Bearer {token}"
    }

    client.post(
        "/api/v1/risk-profiles/",
        headers=headers,
        json={
            "max_loss_amount": 50000,
            "investment_horizon_years": 10
        }
    )

    response = client.post(
        "/api/v1/risk-profiles/",
        headers=headers,
        json={
            "max_loss_amount": 60000,
            "investment_horizon_years": 15
        }
    )

    assert response.status_code == 409


def test_invalid_max_loss_amount(client):
    token = get_auth_token(client)

    response = client.post(
        "/api/v1/risk-profiles/",
        headers={
            "Authorization": f"Bearer {token}"
        },
        json={
            "max_loss_amount": -5000,
            "investment_horizon_years": 10
        }
    )

    assert response.status_code == 422


def test_invalid_investment_horizon(client):
    token = get_auth_token(client)

    response = client.post(
        "/api/v1/risk-profiles/",
        headers={
            "Authorization": f"Bearer {token}"
        },
        json={
            "max_loss_amount": 50000,
            "investment_horizon_years": 0
        }
    )

    assert response.status_code == 422
