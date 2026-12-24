import uuid

import pytest


PASSWORD = "TestPassword123!"


@pytest.fixture
def registered_user(client):

    email = (
        f"user-{uuid.uuid4().hex}@example.com"
    )

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201

    return response.json()


def test_register(client):

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": (
                f"{uuid.uuid4().hex}@example.com"
            ),
            "password": PASSWORD,
        },
    )

    assert response.status_code == 201

    result = response.json()

    assert result["role"] == "user"

    assert "password" not in result

    assert "password_hash" not in result


def test_duplicate_email(
    client,
    registered_user,
):

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": registered_user["email"],
            "password": PASSWORD,
        },
    )

    assert response.status_code == 409


def test_invalid_email(client):

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "invalid-email",
            "password": PASSWORD,
        },
    )

    assert response.status_code == 422


def test_weak_password(client):

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "test@example.com",
            "password": "123",
        },
    )

    assert response.status_code == 422


def test_cannot_register_as_admin(client):

    response = client.post(
        "/api/v1/auth/register",
        json={
            "email": "admin@example.com",
            "password": PASSWORD,
            "role": "admin",
        },
    )

    assert response.status_code == 422


def test_login(
    client,
    registered_user,
):

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": registered_user["email"],
            "password": PASSWORD,
        },
    )

    assert response.status_code == 200

    assert "access_token" in response.json()


def test_wrong_password(
    client,
    registered_user,
):

    response = client.post(
        "/api/v1/auth/login",
        data={
            "username": registered_user["email"],
            "password": "WrongPassword",
        },
    )

    assert response.status_code == 401


def test_get_current_user(
    client,
    registered_user,
):

    login = client.post(
        "/api/v1/auth/login",
        data={
            "username": registered_user["email"],
            "password": PASSWORD,
        },
    )

    assert login.status_code == 200

    token = login.json()["access_token"]

    response = client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": f"Bearer {token}",
        },
    )

    assert response.status_code == 200

    assert (
        response.json()["id"]
        == registered_user["id"]
    )


def test_missing_token(client):

    response = client.get(
        "/api/v1/auth/me"
    )

    assert response.status_code == 401


def test_invalid_token(client):

    response = client.get(
        "/api/v1/auth/me",
        headers={
            "Authorization": "Bearer invalid-token",
        },
    )

    assert response.status_code == 401