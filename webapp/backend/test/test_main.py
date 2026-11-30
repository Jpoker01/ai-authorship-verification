from fastapi import status
from fastapi.testclient import TestClient

from core import config


def test_root_endpoint(client: TestClient):
    """
    Test that root endpoint returns expected data.
    """
    response = client.get("/")
    data = response.json()

    assert response.status_code == status.HTTP_200_OK
    assert data.get("message") == "Authorship Verification DT - backend"
    assert data.get("version") == "1.0.0"
    assert data.get("docs") == "/docs"


def test_return_health_check(client: TestClient):
    """
    Test that health endpoint returns expected data.
    """
    response = client.get("/health")
    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {"status": "ok"}


def test_root_endpoint_method_not_allowed(client):
    """Test that POST is not allowed on root endpoint."""
    response = client.post("/")
    assert response.status_code == 405


def test_health_endpoint_method_not_allowed(client):
    """Test that POST is not allowed on health endpoint."""
    response = client.post("/health")
    assert response.status_code == 405


def test_cors_allows_the_frontend_origin(client: TestClient) -> None:
    """A request from an allowed origin gets the CORS header for that origin."""
    allowed_origin = config.ALLOWED_ORIGINS[0]
    headers = {"Origin": allowed_origin}

    response = client.get("/health", headers=headers)

    assert response.status_code == status.HTTP_200_OK
    assert response.headers["access-control-allow-origin"] == allowed_origin


def test_cors_ignores_another_origin(client: TestClient) -> None:
    """A request from another origin gets no CORS header, so a browser blocks the response."""
    headers = {"Origin": "https://example.com"}

    response = client.get("/health", headers=headers)

    assert "access-control-allow-origin" not in response.headers


def test_cors_sends_no_credentials_header(client: TestClient) -> None:
    """A request from an allowed origin gets no header that allows cookies."""
    allowed_origin = config.ALLOWED_ORIGINS[0]
    headers = {"Origin": allowed_origin}

    response = client.get("/health", headers=headers)

    assert "access-control-allow-credentials" not in response.headers


def test_cors_preflight_allows_the_prediction_request(client: TestClient) -> None:
    """The browser's preflight for POST /predict/ with a JSON body is accepted."""
    allowed_origin = config.ALLOWED_ORIGINS[0]
    headers = {
        "Origin": allowed_origin,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    }

    response = client.options("/predict/", headers=headers)

    assert response.status_code == status.HTTP_200_OK
    assert response.headers["access-control-allow-origin"] == allowed_origin
