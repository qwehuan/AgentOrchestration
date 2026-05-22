"""Idempotent webhook delivery with retry support."""

import asyncio
import hashlib
import hmac
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import httpx

logger = logging.getLogger(__name__)

# Default retry configuration
_DEFAULT_MAX_RETRIES: int = 3
_DEFAULT_BASE_DELAY: float = 1.0
_DEFAULT_BACKOFF_FACTOR: float = 2.0
_DEFAULT_TIMEOUT: float = 30.0


@dataclass
class DeliveryResult:
    """Result of a single webhook delivery attempt."""

    success: bool
    status_code: Optional[int] = None
    body: Optional[str] = None
    error: Optional[str] = None
    attempt: int = 1
    duration_ms: float = 0.0


@dataclass
class WebhookDeliveryState:
    """Persistent state for an ongoing webhook delivery."""

    delivery_id: str
    url: str
    payload: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)
    max_retries: int = _DEFAULT_MAX_RETRIES
    attempts: list[DeliveryResult] = field(default_factory=list)
    completed: bool = False
    final_result: Optional[DeliveryResult] = None


class WebhookDelivery:
    """Delivers webhook callbacks with idempotent retry semantics.

    Features:
      - Exponential backoff between retries
      - Idempotency key headers
      - Configurable per-delivery retry limits
      - Hmac signature support for payload verification
    """

    def __init__(
        self,
        http_client: Optional[httpx.AsyncClient] = None,
        signer: Optional[Callable[[bytes], str]] = None,
    ) -> None:
        self._client = http_client or httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT)
        self._signer = signer or self._default_signer
        self._deliveries: dict[str, WebhookDeliveryState] = {}

    @staticmethod
    def _default_signer(payload: bytes) -> str:
        """Default no-op signer — returns a sha256 hex digest."""
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def hmac_signer(secret: str) -> Callable[[bytes], str]:
        """Create an HMAC-SHA256 signer using the provided secret."""

        def _sign(payload: bytes) -> str:
            return hmac.new(
                secret.encode("utf-8"),
                payload,
                hashlib.sha256,
            ).hexdigest()

        return _sign

    def create_delivery(
        self,
        url: str,
        payload: dict[str, Any],
        headers: Optional[dict[str, str]] = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
    ) -> str:
        """Create a new delivery state and return the delivery ID.

        The delivery is *registered* immediately but not dispatched;
        call :meth:`execute` to begin delivery.
        """
        delivery_id = str(uuid.uuid4())
        delivery_headers = dict(headers or {})
        # Attach an idempotency key
        delivery_headers.setdefault("X-Idempotency-Key", delivery_id)

        self._deliveries[delivery_id] = WebhookDeliveryState(
            delivery_id=delivery_id,
            url=url,
            payload=payload,
            headers=delivery_headers,
            max_retries=max_retries,
        )
        return delivery_id

    async def execute(self, delivery_id: str) -> DeliveryResult:
        """Execute (or retry) a registered delivery.

        Returns the final ``DeliveryResult``.  This method is idempotent:
        : call it multiple times and completed deliveries will return the
        cached result.
        """
        state = self._deliveries.get(delivery_id)
        if not state:
            raise KeyError(f"No delivery found with id {delivery_id}")

        if state.completed and state.final_result is not None:
            return state.final_result

        result = await self._attempt_delivery(state)
        state.attempts.append(result)

        attempt = 1
        while not result.success and attempt < state.max_retries:
            delay = _DEFAULT_BASE_DELAY * (_DEFAULT_BACKOFF_FACTOR ** (attempt - 1))
            logger.info(
                "Delivery %s attempt %d failed; retrying in %.1fs ...",
                delivery_id, attempt + 1, delay,
            )
            await asyncio.sleep(delay)

            attempt += 1
            result = await self._attempt_delivery(state)
            state.attempts.append(result)

        state.completed = True
        state.final_result = result
        return result

    async def _attempt_delivery(self, state: WebhookDeliveryState) -> DeliveryResult:
        """Perform a single HTTP delivery attempt."""
        import json

        payload_bytes = json.dumps(state.payload).encode("utf-8")
        signature = self._signer(payload_bytes)

        headers = dict(state.headers)
        headers.setdefault("Content-Type", "application/json")
        headers["X-Webhook-Signature"] = signature

        start = time.monotonic()
        try:
            response = await self._client.post(
                state.url,
                content=payload_bytes,
                headers=headers,
            )
            duration = (time.monotonic() - start) * 1000
            body = response.text[:4096] if response.text else None

            success = 200 <= response.status_code < 300
            if not success:
                logger.warning(
                    "Delivery to %s returned %d: %s",
                    state.url, response.status_code, body,
                )

            return DeliveryResult(
                success=success,
                status_code=response.status_code,
                body=body,
                attempt=len(state.attempts) + 1,
                duration_ms=duration,
            )
        except httpx.TimeoutException as exc:
            duration = (time.monotonic() - start) * 1000
            logger.warning("Delivery to %s timed out: %s", state.url, exc)
            return DeliveryResult(
                success=False,
                error=f"Timeout: {exc}",
                attempt=len(state.attempts) + 1,
                duration_ms=duration,
            )
        except httpx.RequestError as exc:
            duration = (time.monotonic() - start) * 1000
            logger.warning("Delivery to %s failed: %s", state.url, exc)
            return DeliveryResult(
                success=False,
                error=f"Request error: {exc}",
                attempt=len(state.attempts) + 1,
                duration_ms=duration,
            )
        except Exception as exc:
            duration = (time.monotonic() - start) * 1000
            logger.exception("Unexpected delivery error to %s", state.url)
            return DeliveryResult(
                success=False,
                error=f"Unexpected error: {exc}",
                attempt=len(state.attempts) + 1,
                duration_ms=duration,
            )

    def get_state(self, delivery_id: str) -> Optional[WebhookDeliveryState]:
        """Retrieve the current delivery state (thread-safe read)."""
        return self._deliveries.get(delivery_id)

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()