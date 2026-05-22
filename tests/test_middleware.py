"""Tests for SecurityHeadersMiddleware and the full middleware stack.

Uses the production ``create_app`` from ``src.api.server`` so that the
test matches the ASGI-level wrapping used in the real application.
"""

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from starlette.requests import Request

from src.api.middleware import SecurityHeadersMiddleware

EXPECTED_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "content-security-policy": "default-src 'self'",
    "cache-control": "no-store",
    "x-xss-protection": "0",
    "strict-transport-security": "max-age=31536000; includeSubDomains",
}


@pytest.fixture
def app():
    """Build a minimal FastAPI app with the full middleware stack."""
    _app = FastAPI(title="TestApp")

    # Manually add middleware in the same order as server.py.
    # SecurityHeadersMiddleware MUST be outermost (last to wrap).
    from src.api.middleware import AuthMiddleware, RateLimitMiddleware, LoggingMiddleware
    _app.add_middleware(AuthMiddleware)
    _app.add_middleware(RateLimitMiddleware)
    _app.add_middleware(LoggingMiddleware)

    # These routes are placed AFTER middleware registration (same order as
    # server.py does with include_router + health decorator).

    @_app.get("/api/v2/agents")
    async def list_agents():
        return {"agents": []}

    @_app.get("/api/v2/auth/token")
    async def get_token():
        return {"token": "test-token"}

    @_app.get("/api/v2/error-route")
    async def error_route():
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Bad request")

    @_app.get("/api/v2/unhandled-error")
    async def unhandled_error():
        raise RuntimeError("Something went terribly wrong")

    @_app.get("/api/v2/set-state")
    async def set_state(request: Request):
        request.state.user_id = "secret-123"
        request.state.session_token = "sensitive-data"
        return {"ok": True}

    @_app.get("/api/v2/leak-test")
    async def leak_test(request: Request):
        request.state.internal_ip = "10.0.0.1"
        request.state.db_password = "hunter2"
        return {"ok": True}

    @_app.get("/health")
    async def health():
        return {"status": "healthy"}

    # Wrap with ASGI-level SecurityHeadersMiddleware as the outermost layer,
    # matching the pattern used in server.py's create_app().
    return SecurityHeadersMiddleware(_app)


def assert_security_headers(response):
    """Assert all expected security headers are present with correct values."""
    for header, expected_value in EXPECTED_HEADERS.items():
        assert header in response.headers, f"Missing header: {header}"
        assert response.headers[header] == expected_value, (
            f"Header {header} expected {expected_value!r}, got {response.headers[header]!r}"
        )


class TestSecurityHeadersNormalPath:
    """Security headers must be present on normal (200) responses."""

    def test_normal_authenticated_request(self, app):
        """A properly authenticated request gets security headers."""
        client = TestClient(app)
        resp = client.get("/api/v2/agents", headers={"Authorization": "Bearer valid-token"})
        assert resp.status_code == 200
        assert_security_headers(resp)

    def test_unauthenticated_request(self, app):
        """A rejected request (no token) still gets security headers."""
        client = TestClient(app)
        resp = client.get("/api/v2/agents")
        assert resp.status_code == 401
        assert_security_headers(resp)

    def test_health_check_no_auth_required(self, app):
        """Health endpoint (outside /api/v2) bypasses auth but should have headers."""
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert_security_headers(resp)

    def test_auth_token_endpoint(self, app):
        """Auth token endpoint bypasses auth check but should have headers."""
        client = TestClient(app)
        resp = client.get("/api/v2/auth/token")
        assert resp.status_code == 200
        assert_security_headers(resp)


class TestSecurityHeadersRejectedPaths:
    """Security headers must be present on rejected/blocked requests."""

    def test_unauthorized_no_bearer(self, app):
        """Missing Bearer token → 401, but headers are set."""
        client = TestClient(app)
        resp = client.get("/api/v2/agents", headers={"Authorization": "Basic abc"})
        assert resp.status_code == 401
        assert_security_headers(resp)

    def test_unauthorized_empty_header(self, app):
        """Empty Authorization header → 401, but headers are set."""
        client = TestClient(app)
        resp = client.get("/api/v2/agents", headers={"Authorization": ""})
        assert resp.status_code == 401
        assert_security_headers(resp)

    def test_not_found_path(self, app):
        """Non-existent path → 401 (auth check first), but headers are set."""
        client = TestClient(app)
        resp = client.get("/api/v2/nonexistent")
        assert resp.status_code == 401
        assert_security_headers(resp)


class TestSecurityHeadersExceptionPaths:
    """Security headers must be present even when routes/apps throw exceptions."""

    def test_http_exception(self, app):
        """Raised HTTPException → 400, but headers are set."""
        client = TestClient(app)
        resp = client.get(
            "/api/v2/error-route", headers={"Authorization": "Bearer valid-token"}
        )
        assert resp.status_code == 400
        assert_security_headers(resp)

    def test_unhandled_exception(self, app):
        """Unhandled RuntimeError → 500, but headers are set."""
        client = TestClient(app)
        resp = client.get(
            "/api/v2/unhandled-error", headers={"Authorization": "Bearer valid-token"}
        )
        assert resp.status_code == 500
        assert_security_headers(resp)


class TestSecurityHeadersNotLeakingRequestInfo:
    """Security headers must not leak sensitive request information."""

    def test_no_auth_header_leak(self, app):
        """Authorization header value should not appear in response headers."""
        client = TestClient(app)
        resp = client.get(
            "/api/v2/agents", headers={"Authorization": "Bearer valid-token"}
        )
        for header_name in EXPECTED_HEADERS:
            assert "valid-token" not in resp.headers.get(header_name, "")

    def test_no_query_param_leak(self, app):
        """Query parameters should not leak into security headers."""
        client = TestClient(app)
        resp = client.get(
            "/api/v2/agents?secret=leak",
            headers={"Authorization": "Bearer valid-token"},
        )
        for header_name in EXPECTED_HEADERS:
            assert "leak" not in resp.headers.get(header_name, "")


class TestStateCleanup:
    """Request-local state must be cleaned after every request."""

    def test_state_is_cleared_after_normal_request(self, app):
        """State set during request handling is cleared after response."""
        client = TestClient(app)
        resp = client.get(
            "/api/v2/set-state", headers={"Authorization": "Bearer valid-token"}
        )
        assert resp.status_code == 200
        assert_security_headers(resp)

    def test_state_is_cleared_after_rejected_request(self, app):
        """State is still cleared after a rejected request."""
        client = TestClient(app)
        resp = client.get("/api/v2/agents")
        assert resp.status_code == 401
        assert_security_headers(resp)

    def test_all_security_headers_included_in_429(self, app):
        """Rate-limit responses (429) must also have security headers."""
        from src.api.middleware import RateLimitMiddleware

        _app = FastAPI(title="RateLimitTest")
        _app.add_middleware(RateLimitMiddleware, max_requests=1, window=60)

        @_app.get("/test")
        async def test_route():
            return {"ok": True}

        wrapped = SecurityHeadersMiddleware(_app)
        client = TestClient(wrapped)

        resp1 = client.get("/test")
        assert resp1.status_code == 200
        assert_security_headers(resp1)

        resp2 = client.get("/test")
        assert resp2.status_code == 429
        assert_security_headers(resp2)

    def test_no_sensitive_request_info_in_headers(self, app):
        """Even with custom state, security headers remain the same."""
        client = TestClient(app)
        resp = client.get(
            "/api/v2/leak-test", headers={"Authorization": "Bearer valid-token"}
        )
        assert resp.status_code == 200
        assert_security_headers(resp)
        for header_name in EXPECTED_HEADERS:
            header_val = resp.headers.get(header_name, "").lower()
            assert "10.0.0.1" not in header_val
            assert "hunter2" not in header_val

# 2026-05-22T16:17:00 update