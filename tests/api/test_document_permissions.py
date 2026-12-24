import uuid
import asyncio

import pytest

from app.models.document import Document


PASSWORD = "TestPassword123!"


def register_and_login(client):

    email = (
        f"user-{uuid.uuid4().hex}@example.com"
    )

    register = client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "password": PASSWORD,
        },
    )

    assert register.status_code == 201

    user = register.json()

    login = client.post(
        "/api/v1/auth/login",
        data={
            "username": email,
            "password": PASSWORD,
        },
    )

    assert login.status_code == 200

    return {
        "id": user["id"],
        "token": login.json()["access_token"],
    }


def auth_headers(user):

    return {
        "Authorization": (
            f"Bearer {user['token']}"
        ),
    }


@pytest.fixture
def document_scenario(
    client,
    test_session_factory,
):

    alice = register_and_login(client)

    bob = register_and_login(client)

    async def seed_document():

        async with test_session_factory() as session:

            async with session.begin():

                document = Document(
                    owner_id=uuid.UUID(alice["id"]),
                    filename="alice_handbook.pdf",
                    storage_key=(
                        f"test/{uuid.uuid4()}.pdf"
                    ),
                    file_type="pdf",
                    file_size=1024,
                    checksum="a" * 64,
                    status="ready",
                )

                session.add(document)

                await session.flush()

                document_id = str(document.id)

            return document_id

    document_id = asyncio.run(
        seed_document()
    )

    return {
        "alice": alice,
        "bob": bob,
        "document_id": document_id,
    }


def test_owner_can_access_document(
    client,
    document_scenario,
):

    scenario = document_scenario

    response = client.get(
        f"/api/v1/documents/{scenario['document_id']}",
        headers=auth_headers(
            scenario["alice"]
        ),
    )

    assert response.status_code == 200

    assert (
        response.json()["filename"]
        == "alice_handbook.pdf"
    )


def test_other_user_cannot_access_document(
    client,
    document_scenario,
):

    scenario = document_scenario

    response = client.get(
        f"/api/v1/documents/{scenario['document_id']}",
        headers=auth_headers(
            scenario["bob"]
        ),
    )

    assert response.status_code == 404


def test_document_list_is_isolated(
    client,
    document_scenario,
):

    scenario = document_scenario

    alice_response = client.get(
        "/api/v1/documents",
        headers=auth_headers(
            scenario["alice"]
        ),
    )

    bob_response = client.get(
        "/api/v1/documents",
        headers=auth_headers(
            scenario["bob"]
        ),
    )

    assert alice_response.status_code == 200

    assert bob_response.status_code == 200

    assert len(alice_response.json()) == 1

    assert bob_response.json() == []


def test_documents_require_authentication(
    client,
):

    response = client.get(
        "/api/v1/documents"
    )

    assert response.status_code == 401


def test_nonexistent_document(
    client,
    document_scenario,
):

    response = client.get(
        f"/api/v1/documents/{uuid.uuid4()}",
        headers=auth_headers(
            document_scenario["alice"]
        ),
    )

    assert response.status_code == 404