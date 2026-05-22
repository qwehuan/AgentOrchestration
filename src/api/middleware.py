"""API middleware components."""

import time
import logging
from typing import Callable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from .auth_service import extract_credentials, validate_token, check_scope

logger = logging.getLogger(__name__)


class AuthMiddleware(BaseHTTPMiddleware):
    """Authentication & authorization middleware.

    Protects all ``/api/v2/`` routes *except* ``/api/v2/auth/token``
    by:

    1. Normalising the URL path (trailing-slash removal) before
       path matching so that a trailing-slash redirect cannot bypass
       the auth guard.
    2. Extracting credentials from the ``Authorization: Bearer``
       header **or** the ``session`` cookie (via
       :func:`auth_service.extract_credentials`).
    3. Validating the token (expiry, revocation) via
       :func:`auth_service.validate_token`.
    4. Checking the principal has at least the minimum scope required
       by the HTTP method (GET → ``agent:read``, POST → ``agent:write``,
       DELETE → ``agent:delete``, others → ``agent:read``).

    Returns
    -------
    - **200/2xx** – credentials valid and scope sufficient; request
      proceeds to the route.
    - **401** – missing, expired, revoked, or unknown token.
    - **403** – valid token but insufficient scope for the HTTP method.
    """

    # Map HTTP verbs to the minimum scope required
    _SCOPE_MAP: dict[str, str] = {
        "GET": "agent:read",
        "POST": "agent:write",
        "PUT": "agent:write",
        "PATCH": "agent:write",
        "DELETE": "agent:delete",
    }
    _DEFAULT_SCOPE = "agent:read"
    _PUBLIC_PATHS = frozenset({
        "/api/v2/auth/token",
    })

    def _normalise_path(self, path: str) -> str:
        """Strip a single trailing slash (if present) for path matching.

        We only strip the trailing slash for *matching* purposes so that
        ``/api/v2/agents`` and ``/api/v2/agents/`` are treated the same
        way.  The actual redirect behaviour (if any) is left to FastAPI's
        route resolver.
        """
        if len(path) > 1 and path.endswith("/"):
            return path.rstrip("/")
        return path

    def _required_scope(self, method: str) -> str:
        return self._SCOPE_MAP.get(method.upper(), self._DEFAULT_SCOPE)

    def _is_protected(self, path: str) -> bool:
        normalised = self._normalise_path(path)
        if normalised in self._PUBLIC_PATHS:
            return False
        return normalised.startswith("/api/v2")

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        if not self._is_protected(str(request.url.path)):
            return await call_next(request)

        # 1. Extract credentials (Bearer header or session cookie)
        token = extract_credentials(request)
        if not token:
            return Response(status_code=401, content="Unauthorized")

        # 2. Validate token (existence, expiry, revocation)
        principal = validate_token(token)
        if principal is None:
            return Response(status_code=401, content="Unauthorized")

        # 3. Check scope
        required = self._required_scope(request.method)
        if not check_scope(principal, required):
            return Response(status_code=403, content="Forbidden")

        # Attach principal so downstream handlers can inspect it
        request.state.principal = principal

        return await call_next(request)


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, max_requests: int = 100, window: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window = window
        self._requests = {}

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        client_ip = request.client.host if request.client else "unknown"
        now = time.time()

        if client_ip not in self._requests:
            self._requests[client_ip] = []

        self._requests[client_ip] = [t for t in self._requests[client_ip] if now - t < self.window]

        if len(self._requests[client_ip]) >= self.max_requests:
            return Response(status_code=429, content="Too many requests")

        self._requests[client_ip].append(now)
        return await call_next(request)


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.time()
        response = await call_next(request)
        duration = time.time() - start
        logger.info(f"{request.method} {request.url.path} {response.status_code} {duration:.3f}s")
        return response


class SecurityHeadersMiddleware:
    """ASGI middleware that ensures security headers are set on every response.

    Registered as the outermost middleware so it wraps all other middleware.
    Uses ASGI-level interception to guarantee headers are applied on every
    response, including when inner ``BaseHTTPMiddleware`` subclasses return
    raw Response objects (a known Starlette limitation).
    """

    SECURITY_HEADERS = [
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"content-security-policy", b"default-src 'self'"),
        (b"cache-control", b"no-store"),
        (b"x-xss-protection", b"0"),
        (b"strict-transport-security", b"max-age=31536000; includeSubDomains"),
    ]

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def send_with_headers(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                existing = dict(message.get("headers", []) or [])
                for name, value in self.SECURITY_HEADERS:
                    if name not in existing:
                        existing[name] = value
                message["headers"] = list(existing.items())
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        except Exception:
            # Only send a fallback 500 if no response has been sent yet.
            # Starlette's own ServerErrorMiddleware handles the response first
            # (with headers already injected via send_with_headers) and then
            # re-raises, so we must avoid a double write.
            if not response_started:
                logger.exception("Unhandled exception in middleware stack")
                await send({
                    "type": "http.response.start",
                    "status": 500,
                    "headers": list(self.SECURITY_HEADERS),
                })
                await send({
                    "type": "http.response.body",
                    "body": b"Internal Server Error",
                })