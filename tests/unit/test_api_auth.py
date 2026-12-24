"""Optional API key: off by default, and when set nothing but /health answers without it."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from pydantic import SecretStr
from starlette.websockets import WebSocketDisconnect

from restorax.config import settings

KEY = "correct-horse-battery-staple"
AUTH = {"X-API-Key": KEY}
FRONTEND = "http://localhost:3000"
EVIL = "http://localhost:9999"


@pytest.fixture
def client() -> TestClient:
    from restorax.api.app import create_app

    return TestClient(create_app())  # no lifespan: nothing here touches the database


@pytest.fixture
def locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "api_key", SecretStr(KEY))


def _log_in(client: TestClient) -> None:
    assert client.post("/auth/session", headers=AUTH).status_code == 204


def test_everything_is_open_while_no_key_is_configured(client: TestClient) -> None:
    assert client.get("/models").status_code == 200


@pytest.mark.usefixtures("locked")
@pytest.mark.parametrize("path", ["/models", "/jobs", "/metrics", "/docs", "/files/x.png"])
def test_requests_without_a_key_get_401(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 401


@pytest.mark.usefixtures("locked")
def test_health_stays_open_for_probes(client: TestClient) -> None:
    assert client.get("/health").status_code == 200


@pytest.mark.usefixtures("locked")
def test_wrong_key_gets_401_and_no_cookie(client: TestClient) -> None:
    wrong = {"X-API-Key": KEY + "x"}

    assert client.get("/models", headers=wrong).status_code == 401
    login = client.post("/auth/session", headers=wrong)
    assert login.status_code == 401
    assert "set-cookie" not in login.headers


@pytest.mark.usefixtures("locked")
def test_right_key_header_is_accepted(client: TestClient) -> None:
    assert client.get("/models", headers=AUTH).status_code == 200


@pytest.mark.usefixtures("locked")
def test_login_sets_a_strict_http_only_cookie_that_does_not_contain_the_key(
    client: TestClient,
) -> None:
    cookie = client.post("/auth/session", headers=AUTH).headers["set-cookie"]

    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    assert KEY not in cookie
    assert client.get("/models").status_code == 200  # the cookie alone is enough


@pytest.mark.usefixtures("locked")
def test_cookie_stops_working_when_the_key_changes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _log_in(client)
    monkeypatch.setattr(settings, "api_key", SecretStr("rotated"))

    assert client.get("/models").status_code == 401


@pytest.mark.usefixtures("locked")
def test_cookie_cannot_be_used_to_write_from_another_origin(client: TestClient) -> None:
    """SameSite does not separate ports, so another local app could send our cookie."""
    _log_in(client)

    assert client.delete("/pipelines/none", headers={"Origin": EVIL}).status_code == 403
    assert client.post("/auth/session", headers={"Origin": FRONTEND}).status_code == 204


@pytest.mark.usefixtures("locked")
def test_browser_preflight_needs_no_key(client: TestClient) -> None:
    preflight = client.options(
        "/models",
        headers={
            "Origin": FRONTEND,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "x-api-key",
        },
    )

    assert preflight.status_code == 200


@pytest.mark.usefixtures("locked")
def test_401_carries_cors_headers_so_the_frontend_can_read_it(client: TestClient) -> None:
    response = client.get("/models", headers={"Origin": FRONTEND})

    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == FRONTEND


@pytest.mark.usefixtures("locked")
def test_websocket_without_a_key_is_refused(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/jobs/1/progress"):
        pass


def _echo_app() -> TestClient:
    """The real progress socket needs Redis; the check in front of it does not."""
    from restorax.api.auth import ApiKeyMiddleware, router

    app = FastAPI()
    app.add_middleware(ApiKeyMiddleware)
    app.include_router(router)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text("in")
        await websocket.close()

    return TestClient(app)


@pytest.mark.usefixtures("locked")
def test_websocket_accepts_the_cookie_only_from_a_trusted_origin() -> None:
    client = _echo_app()
    _log_in(client)

    with client.websocket_connect("/ws", headers={"Origin": FRONTEND}) as ws:
        assert ws.receive_text() == "in"
    with (
        pytest.raises(WebSocketDisconnect),
        client.websocket_connect("/ws", headers={"Origin": EVIL}),
    ):
        pass


def test_error_reports_leave_out_the_key_and_the_cookie() -> None:
    from restorax.telemetry import _drop_credentials

    event = {
        "request": {
            "headers": {"X-API-Key": KEY, "cookie": "restorax_session=abc", "host": "x"},
            "cookies": {"restorax_session": "abc"},
        }
    }

    sent = _drop_credentials(event, {})

    assert KEY not in str(sent) and "abc" not in str(sent)
    assert sent["request"]["headers"]["host"] == "x"
