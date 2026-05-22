"""Tests for webhook endpoint security hardening."""

import json
import pytest
from unittest.mock import patch, AsyncMock, MagicMock

from src.common.config import Config
from src.webhooks.validator import EndpointValidator, ValidationResult
from src.webhooks.delivery import WebhookDelivery, DeliveryResult
from src.webhooks.router import _get_validator, _get_delivery


# ── Fixtures ────────────────────────────────────────────────────────


@pytest.fixture
def config():
    cfg = Config()
    # Reset to safe defaults for each test
    cfg.set("webhooks.allow_localhost", False)
    return cfg


@pytest.fixture
def validator(config):
    return EndpointValidator(config)


@pytest.fixture
def delivery():
    return WebhookDelivery()


# ── EndpointValidator — URL parsing & basic validation ──────────────


class TestEndpointValidator:
    def test_rejects_empty_url(self, validator):
        result = validator.validate("")
        assert result.valid is False
        assert "empty" in (result.reason or "").lower()

    def test_rejects_none_url(self, validator):
        result = validator.validate(None)
        assert result.valid is False

    def test_rejects_missing_scheme(self, validator):
        result = validator.validate("example.com/webhook")
        assert result.valid is False
        assert "scheme" in (result.reason or "").lower()

    def test_rejects_unsupported_scheme(self, validator):
        result = validator.validate("ftp://example.com/hook")
        assert result.valid is False
        assert "scheme" in (result.reason or "").lower()

    def test_rejects_missing_hostname(self, validator):
        result = validator.validate("https:///path")
        assert result.valid is False
        assert "hostname" in (result.reason or "").lower()

    def test_valid_public_url(self, validator):
        result = validator.validate("https://hooks.example.com/callback")
        assert result.valid is True
        assert result.hostname == "hooks.example.com"

    def test_valid_url_with_port(self, validator):
        result = validator.validate("https://api.example.com:8443/webhook")
        assert result.valid is True
        assert result.port == 8443


# ── EndpointValidator — Localhost / private IP rejection ────────────


class TestEndpointValidatorLocalhost:
    def test_rejects_localhost_hostname(self, validator):
        result = validator.validate("http://localhost:8000/webhook")
        assert result.valid is False
        assert "localhost" in (result.reason or "").lower()

    def test_rejects_127_0_0_1(self, validator):
        result = validator.validate("http://127.0.0.1:8000/webhook")
        assert result.valid is False

    def test_rejects_0_0_0_0(self, validator):
        result = validator.validate("http://0.0.0.0:8000/webhook")
        assert result.valid is False

    def test_rejects_ipv6_loopback(self, validator):
        result = validator.validate("http://[::1]:8000/webhook")
        assert result.valid is False

    def test_allow_localhost_flag(self, config):
        """When ALLOW_LOCALHOST is True, localhost URLs pass."""
        config.set("webhooks.allow_localhost", True)
        v = EndpointValidator(config)
        result = v.validate("http://localhost:8000/webhook")
        assert result.valid is True

    def test_allow_localhost_with_127_0_0_1(self, config):
        config.set("webhooks.allow_localhost", True)
        v = EndpointValidator(config)
        result = v.validate("http://127.0.0.1:9000/callback")
        assert result.valid is True


class TestEndpointValidatorPrivateIP:
    def test_rejects_private_10_x(self, validator):
        result = validator.validate("http://10.0.0.5:8080/hook")
        assert result.valid is False
        assert "private" in (result.reason or "").lower()

    def test_rejects_private_192_168(self, validator):
        result = validator.validate("http://192.168.1.100:80/hook")
        assert result.valid is False

    def test_rejects_private_172_16(self, validator):
        result = validator.validate("http://172.16.0.1:443/hook")
        assert result.valid is False

    def test_allow_private_with_flag(self, config):
        config.set("webhooks.allow_localhost", True)
        v = EndpointValidator(config)
        result = v.validate("http://192.168.1.50:3000/hook")
        assert result.valid is True


# ── WebhookDelivery ─────────────────────────────────────────────────


class TestWebhookDelivery:
    @pytest.mark.asyncio
    async def test_create_delivery(self, delivery):
        delivery_id = delivery.create_delivery(
            url="https://example.com/hook",
            payload={"event": "test"},
        )
        assert delivery_id is not None
        state = delivery.get_state(delivery_id)
        assert state is not None
        assert state.url == "https://example.com/hook"
        assert state.payload == {"event": "test"}
        assert state.completed is False

    @pytest.mark.asyncio
    async def test_create_delivery_includes_idempotency_key(self, delivery):
        delivery_id = delivery.create_delivery(
            url="https://example.com/hook",
            payload={"event": "test"},
        )
        state = delivery.get_state(delivery_id)
        assert "X-Idempotency-Key" in state.headers
        assert state.headers["X-Idempotency-Key"] == delivery_id

    @pytest.mark.asyncio
    async def test_execute_unknown_delivery_raises(self, delivery):
        with pytest.raises(KeyError):
            await delivery.execute("nonexistent-id")

    @pytest.mark.asyncio
    async def test_successful_delivery(self, delivery):
        with patch.object(delivery._client, "post", new_callable=AsyncMock) as mock_post:
            mock_response = AsyncMock()
            mock_response.status_code = 200
            mock_response.text = json.dumps({"ok": True})
            mock_post.return_value = mock_response

            delivery_id = delivery.create_delivery(
                url="https://example.com/hook",
                payload={"event": "test"},
            )
            result = await delivery.execute(delivery_id)

            assert result.success is True
            assert result.status_code == 200

    @pytest.mark.asyncio
    async def test_delivery_non_2xx_failure(self, delivery):
        with patch.object(delivery._client, "post", new_callable=AsyncMock) as mock_post:
            mock_response = AsyncMock()
            mock_response.status_code = 500
            mock_response.text = json.dumps({"error": "internal"})
            mock_post.return_value = mock_response

            delivery_id = delivery.create_delivery(
                url="https://example.com/hook",
                payload={"event": "test"},
            )
            result = await delivery.execute(delivery_id)

            assert result.success is False
            assert result.status_code == 500

    @pytest.mark.asyncio
    async def test_retry_on_timeout(self, delivery):
        """Delivery with max_retries=2 should retry once on timeout."""
        mock_post = AsyncMock()
        mock_post.side_effect = __import__("httpx").TimeoutException("timed out")

        with patch.object(delivery._client, "post", mock_post):
            delivery_id = delivery.create_delivery(
                url="https://example.com/hook",
                payload={"event": "test"},
                max_retries=2,
            )
            result = await delivery.execute(delivery_id)

            assert result.success is False
            assert "timeout" in (result.error or "").lower()
            # Should have attempted twice (initial + 1 retry)
            state = delivery.get_state(delivery_id)
            assert len(state.attempts) == 2

    @pytest.mark.asyncio
    async def test_idempotent_execution(self, delivery):
        """Calling execute() multiple times returns cached result."""
        with patch.object(delivery._client, "post", new_callable=AsyncMock) as mock_post:
            mock_response = AsyncMock()
            mock_response.status_code = 200
            mock_response.text = "ok"
            mock_post.return_value = mock_response

            delivery_id = delivery.create_delivery(
                url="https://example.com/hook",
                payload={"event": "test"},
            )
            result1 = await delivery.execute(delivery_id)
            result2 = await delivery.execute(delivery_id)

            assert result1.success == result2.success
            # The mock should only be called once because the second
            # call returns cached state
            assert mock_post.call_count == 1

    @pytest.mark.asyncio
    async def test_delivery_includes_signature_header(self, delivery):
        with patch.object(delivery._client, "post", new_callable=AsyncMock) as mock_post:
            mock_response = AsyncMock()
            mock_response.status_code = 200
            mock_response.text = "ok"
            mock_post.return_value = mock_response

            delivery_id = delivery.create_delivery(
                url="https://example.com/hook",
                payload={"event": "signed"},
            )
            await delivery.execute(delivery_id)

            # Check that signature header was sent
            call_kwargs = mock_post.call_args[1]
            headers = call_kwargs.get("headers", {})
            assert "X-Webhook-Signature" in headers

    @pytest.mark.asyncio
    async def test_hmac_signer(self):
        signer = WebhookDelivery.hmac_signer("my-secret")
        sig1 = signer(b"payload-data")
        sig2 = signer(b"payload-data")
        assert sig1 == sig2  # deterministic

        sig3 = signer(b"different-data")
        assert sig1 != sig3

    @pytest.mark.asyncio
    async def test_close(self, delivery):
        with patch.object(delivery._client, "aclose", new_callable=AsyncMock) as mock_close:
            await delivery.close()
            mock_close.assert_awaited_once()


# ── FastAPI Router (integration with TestClient) ────────────────────


class TestWebhookRouter:
    @pytest.fixture
    def client(self):
        from fastapi import FastAPI
        from starlette.testclient import TestClient

        app = FastAPI()
        app.include_router(
            __import__("src.webhooks.router", fromlist=["router"]).router,
            prefix="/api/v2",
        )
        return TestClient(app)

    def test_register_valid_url(self, client):
        response = client.post(
            "/api/v2/webhooks/register",
            json={"url": "https://hooks.example.com/callback"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "registered"
        assert "delivery_id" in data

    def test_register_rejects_localhost(self, client):
        response = client.post(
            "/api/v2/webhooks/register",
            json={"url": "http://localhost:8000/webhook"},
        )
        assert response.status_code == 422
        data = response.json()
        assert "webhook_validation_failed" in str(data.get("detail", {}))

    def test_register_rejects_private_ip(self, client):
        response = client.post(
            "/api/v2/webhooks/register",
            json={"url": "http://192.168.1.1:8080/hook"},
        )
        assert response.status_code == 422
        data = response.json()
        assert "webhook_validation_failed" in str(data.get("detail", {}))

    def test_validate_url_endpoint(self, client):
        response = client.get(
            "/api/v2/webhooks/validate-url",
            params={"url": "https://valid.example.com/hook"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is True

    def test_validate_url_localhost(self, client):
        response = client.get(
            "/api/v2/webhooks/validate-url",
            params={"url": "http://127.0.0.1:8000/hook"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["valid"] is False

    def test_status_unknown_delivery(self, client):
        response = client.get("/api/v2/webhooks/status/unknown-id")
        assert response.status_code == 404

    def test_trigger_unknown_delivery(self, client):
        response = client.post(
            "/api/v2/webhooks/trigger/unknown-id",
            json={"event": "test"},
        )
        assert response.status_code == 404

    def test_register_and_trigger_flow(self, client):
        # Register
        reg = client.post(
            "/api/v2/webhooks/register",
            json={"url": "https://httpbin.org/post"},
        )
        assert reg.status_code == 200
        delivery_id = reg.json()["delivery_id"]

        # Status should show it as not completed
        status = client.get(f"/api/v2/webhooks/status/{delivery_id}")
        assert status.status_code == 200
        assert status.json()["completed"] is False

    def test_register_with_custom_headers(self, client):
        response = client.post(
            "/api/v2/webhooks/register",
            json={
                "url": "https://hooks.example.com/callback",
                "headers": {"X-Custom": "value123"},
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "registered"


# ── Config integration ──────────────────────────────────────────────


class TestConfigIntegration:
    def test_allow_localhost_default(self):
        """Default ALLOW_LOCALHOST must be False."""
        config = Config()
        assert config.allow_localhost is False

    def test_allow_localhost_enabled(self):
        config = Config()
        config.set("webhooks.allow_localhost", True)
        assert config.allow_localhost is True