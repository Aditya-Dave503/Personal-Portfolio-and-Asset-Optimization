from uuid import uuid4

from models.user import User
from schemas.user import UserResponse


def _register_and_login(client, email: str, password: str = "StrongPassword123"):
    reg = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password},
    )
    assert reg.status_code == 201
    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]
    return reg.json(), {"Authorization": f"Bearer {token}"}


def test_unauthenticated_post_users_cannot_bypass_registration(client, isolated_db):
    email = f"bypass_{uuid4().hex}@example.com"
    response = client.post(
        "/api/v1/users/",
        json={"email": email, "password": "StrongPassword123"},
    )
    assert response.status_code == 405
    assert isolated_db.query(User).filter(User.email == email).first() is None


def test_authenticated_post_users_cannot_bypass_registration(client, isolated_db):
    _, headers = _register_and_login(client, f"owner_{uuid4().hex}@example.com")
    other_email = f"bypass_auth_{uuid4().hex}@example.com"
    response = client.post(
        "/api/v1/users/",
        headers=headers,
        json={"email": other_email, "password": "StrongPassword123"},
    )
    assert response.status_code == 405
    assert isolated_db.query(User).filter(User.email == other_email).first() is None


def test_get_users_root_requires_authentication(client):
    response = client.get("/api/v1/users/")
    assert response.status_code in (401, 403)


def test_get_user_by_id_requires_authentication(client):
    assert client.get("/api/v1/users/1").status_code in (401, 403)
    assert client.get("/api/v1/users/999999").status_code in (401, 403)


def test_authenticated_user_can_read_own_profile_and_not_others(client):
    user1, headers1 = _register_and_login(client, f"user1_{uuid4().hex}@example.com")
    user2, _ = _register_and_login(client, f"user2_{uuid4().hex}@example.com")

    me_root = client.get("/api/v1/users/", headers=headers1)
    assert me_root.status_code == 200
    assert me_root.json()["id"] == user1["id"]
    assert me_root.json()["email"] == user1["email"]
    assert "password_hash" not in me_root.json()

    own = client.get(f"/api/v1/users/{user1['id']}", headers=headers1)
    assert own.status_code == 200
    assert own.json()["email"] == user1["email"]
    assert "password_hash" not in own.json()

    other = client.get(f"/api/v1/users/{user2['id']}", headers=headers1)
    assert other.status_code == 404


def test_user_response_supports_from_attributes(isolated_db):
    user = User(email=f"orm_{uuid4().hex}@example.com", password_hash="hashed")
    isolated_db.add(user)
    isolated_db.commit()
    isolated_db.refresh(user)

    validated = UserResponse.model_validate(user)
    assert validated.id == user.id
    assert validated.email == user.email
    assert validated.created_at == user.created_at
