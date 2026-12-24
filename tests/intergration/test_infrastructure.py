from fastapi.testclient import TestClient

from app.main import create_app


def test_dependencies_are_ready():

    with TestClient(create_app()) as client:

        response = client.get("/health/ready")

        assert response.status_code == 200

        result = response.json()

        assert result["dependencies"]["postgres"]
        assert result["dependencies"]["redis"]