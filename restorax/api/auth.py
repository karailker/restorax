"""Optional API-key protection, off while ``RESTORAX_API_KEY`` is empty.

API clients send ``X-API-Key``. A browser cannot add headers to ``<img>``, download
links or WebSockets, so it trades the key once for a cookie at ``POST /auth/session``.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from urllib.parse import urlsplit

from fastapi import APIRouter, Request, Response
from starlette.requests import HTTPConnection
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from restorax.config import settings

_COOKIE = "restorax_session"
_OPEN_PATHS = {"/health"}  # container and load-balancer probes
_READ_ONLY = {"GET", "HEAD", "OPTIONS"}


def _session_token(key: str) -> str:
    """Cookie value: proves the key was known without storing it in the browser."""
    return hmac.new(key.encode(), b"restorax-session", hashlib.sha256).hexdigest()


def _same(given: str, expected: str) -> bool:
    return secrets.compare_digest(given.encode(), expected.encode())


def _trusted_origin(conn: HTTPConnection) -> bool:
    origin = conn.headers.get("origin")
    if origin is None:  # browsers always send it on writes and WebSockets
        return True
    return origin in settings.cors_origins or urlsplit(origin).netloc == conn.headers.get("host")


def _refusal(scope: Scope, key: str) -> tuple[int, str] | None:
    conn = HTTPConnection(scope)
    header = conn.headers.get("x-api-key")
    if header is not None:
        return None if _same(header, key) else (401, "Invalid API key")
    if not _same(conn.cookies.get(_COOKIE, ""), _session_token(key)):
        return 401, "API key required"
    # A cookie travels on its own, and SameSite ignores ports, so check who is asking.
    writes = scope["type"] == "websocket" or scope["method"] not in _READ_ONLY
    if writes and not _trusted_origin(conn):
        return 403, "Origin not allowed"
    return None


class ApiKeyMiddleware:
    """Guards every HTTP route, static file and WebSocket in one place."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        key = settings.api_key.get_secret_value()
        if key and scope["type"] in ("http", "websocket") and scope["path"] not in _OPEN_PATHS:
            refusal = _refusal(scope, key)
            if refusal:
                status, detail = refusal
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await JSONResponse({"detail": detail}, status)(scope, receive, send)
                return
        await self.app(scope, receive, send)


router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/session", status_code=204)
async def create_session(request: Request, response: Response) -> None:
    """Give a caller who passed the check above a cookie for the browser."""
    key = settings.api_key.get_secret_value()
    if key:
        response.set_cookie(
            _COOKIE,
            _session_token(key),
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
